"""Item document augmentation with GPT-4o mini, from product METADATA ONLY (lecture 16).

Rules (assignment + professor's Q&A, 2026-11-15):
  * Only GPT-4o mini; at most 1,000 API requests in total (one request with many products = one call).
  * Only catalog.json fields (title, store, features, description) are sent. Review text is never
    read by this script, so it can never be sent.
  * Allowed outputs: search keywords / alternative expressions, synthetic reviews paired with product
    IDs, plausible usage scenarios inferred from the metadata.
  * Every prompt, output and the running call count are written to llm_logs/.

Each request carries --per_call products and asks, per product, for 2 short synthetic customer reviews
and 6 search keywords (JSON). The result file (--out) maps item_id -> {"reviews": [...], "keywords": [...]};
common.item_text() appends it to the item document when a script runs with --aug_file.
Re-running resumes: finished items are skipped and the call counter continues from llm_logs/summary.json,
so the 1,000-call cap holds across runs.

Usage:
  python src/llm_augment.py --dry_run                 # print the first prompt, no API call
  python src/llm_augment.py --max_calls 1             # one test request (55 products)
  python src/llm_augment.py                           # everything (about 910 requests, --workers in parallel)
Needs:  pip install openai ; export OPENAI_API_KEY=...   (the key is read from the environment only)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, "src")
from common import DATA, SEED, clean_text, load_json

MODEL = "gpt-4o-mini"
HARD_CAP = 1000
LOG_DIR = "llm_logs"
SYSTEM = ("You write short, realistic e-commerce content. Use only the product information you are given; "
          "do not invent brands, sizes or features that are not supported by it.")
INSTRUCTION = (
    "Below are product listings (id, title, brand, features, description). For EACH product write:\n"
    "1. \"reviews\": 2 short realistic customer reviews (one sentence each) describing how a buyer would use "
    "and experience the product, mentioning concrete attributes such as product type, color, pattern, "
    "material, size or intended use when the listing gives them.\n"
    "2. \"keywords\": 6 search keywords or alternative names a shopper might use for this product.\n"
    "Return only a JSON object mapping each product id to {\"reviews\": [...], \"keywords\": [...]}, "
    "with every given id present.\n\nProducts:\n")


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_call", type=int, default=55, help="products per request")
    ap.add_argument("--max_calls", type=int, default=HARD_CAP, help="stop after this many requests in total")
    ap.add_argument("--desc_words", type=int, default=70, help="description words sent per product")
    ap.add_argument("--feat_words", type=int, default=50, help="feature words sent per product")
    ap.add_argument("--out", default=os.path.join(LOG_DIR, "item_aug.json"))
    ap.add_argument("--workers", type=int, default=6,
                    help="requests in flight at once (each request still counts once toward the 1,000 cap)")
    ap.add_argument("--dry_run", action="store_true")
    return ap.parse_args()


def listing(item, args):
    def words(v, n):
        v = " ".join(map(str, v)) if isinstance(v, (list, tuple)) else (v or "")
        return " ".join(clean_text(v).split()[:n])
    return {"id": item["item_id"], "title": words(item.get("title"), 40), "brand": words(item.get("store"), 8),
            "features": words(item.get("features"), args.feat_words),
            "description": words(item.get("description"), args.desc_words)}


def as_list(v):
    """The model may return a list or one comma/newline-separated string; keep non-empty strings."""
    if isinstance(v, str):
        v = v.replace("\n", ",").split(",")
    if not isinstance(v, (list, tuple)):
        return []
    return [str(x).strip() for x in v if str(x).strip()]


def main():
    args = get_args()
    os.makedirs(LOG_DIR, exist_ok=True)
    summary_path = os.path.join(LOG_DIR, "summary.json")
    summary = load_json(summary_path) if os.path.exists(summary_path) else {"model": MODEL, "calls": 0,
                                                                             "prompt_tokens": 0, "completion_tokens": 0}
    out = load_json(args.out) if os.path.exists(args.out) else {}
    catalog = load_json(f"{DATA}/catalog.json")  # the only data file this script reads
    todo = [it for it in catalog if it["item_id"] not in out]
    print(f"{len(out)} items done, {len(todo)} to go, {summary['calls']} calls used so far (cap {HARD_CAP})")

    def build(batch):
        body = "\n".join(json.dumps(listing(it, args), ensure_ascii=False) for it in batch)
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTION + body}]

    if args.dry_run:
        msgs = build(todo[:args.per_call])
        print(msgs[0]["content"] + "\n---\n" + msgs[1]["content"][:3000])
        return

    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from openai import OpenAI
    client = OpenAI(max_retries=0, timeout=300)  # OPENAI_API_KEY from the environment; no hidden retries
    cap = min(args.max_calls, HARD_CAP)
    calls_log = open(os.path.join(LOG_DIR, "calls.jsonl"), "a", encoding="utf-8")

    def request(batch, msgs):
        """One API request (runs in a worker thread). Returns (text, usage, error, seconds)."""
        t0 = time.time()
        try:
            r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0.3, seed=SEED,
                                               response_format={"type": "json_object"}, max_tokens=12000)
            usage = {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens}
            return r.choices[0].message.content or "", usage, None, time.time() - t0
        except Exception as e:  # keep going; the missing items are retried later
            if "429" in repr(e) or "RateLimit" in type(e).__name__:
                time.sleep(30)  # back off before this worker takes the next request
            return "", {}, repr(e)[:500], time.time() - t0

    # All bookkeeping (call counter, results, logs) happens in this thread only.
    pending, fails, stop = {}, 0, None
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        while todo or pending:
            while todo and len(pending) < args.workers and summary["calls"] < cap and not stop:
                batch, todo = todo[:args.per_call], todo[args.per_call:]
                msgs = build(batch)
                summary["calls"] += 1  # counted before the request, so failed requests count too
                pending[ex.submit(request, batch, msgs)] = (summary["calls"], batch, msgs)
            if not pending:
                break
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in done:
                call_no, batch, msgs = pending.pop(fut)
                text, usage, err, secs = fut.result()
                got = {}
                if usage:
                    summary["prompt_tokens"] += usage["prompt_tokens"]
                    summary["completion_tokens"] += usage["completion_tokens"]
                if not err:
                    try:
                        got = json.loads(text)
                    except Exception as e:
                        err = "json: " + repr(e)[:300]
                ok = 0
                for it in batch:
                    v = got.get(it["item_id"]) if isinstance(got, dict) else None
                    revs = as_list(v.get("reviews")) if isinstance(v, dict) else []
                    if revs:
                        out[it["item_id"]] = {"reviews": revs[:2], "keywords": as_list(v.get("keywords"))[:6]}
                        ok += 1
                    else:
                        todo.append(it)  # retry later
                calls_log.write(json.dumps({"call": call_no, "model": MODEL,
                                            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(secs, 1),
                                            "item_ids": [it["item_id"] for it in batch], "messages": msgs,
                                            "output": text, "usage": usage, "error": err, "items_ok": ok},
                                           ensure_ascii=False) + "\n")
                calls_log.flush()
                # Stop sending (instead of burning the 1,000-call budget on requests that cannot succeed)
                # when the key is out of credit / over its spending limit, or after many failures in a row.
                fails = fails + 1 if err else 0
                if err and ("insufficient_quota" in err or "billing" in err.lower()):
                    stop = "the API key is out of credit or over its spending limit"
                elif fails >= 8:
                    stop = f"{fails} failed requests in a row"
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(out, f, ensure_ascii=False)
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=1)
                print(f"call {call_no}: {ok}/{len(batch)} items ok in {secs:.0f}s, {len(out)} done, "
                      f"{len(todo)} left, {summary['calls']} calls used"
                      + (f" | error {err[:120]}" if err else ""), flush=True)
    calls_log.close()
    if stop:
        print(f"STOPPED: {stop}. Finished items are saved; fix the cause and run the same command again "
              f"to continue from {len(out)} items / {summary['calls']} calls.")
    print(f"finished: {len(out)} items augmented, {summary['calls']} calls in total, "
          f"tokens in/out {summary['prompt_tokens']}/{summary['completion_tokens']}")


if __name__ == "__main__":
    main()
