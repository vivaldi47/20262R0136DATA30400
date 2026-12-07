# DATA304 Final Project: Which Product Are These Reviews About?

## Environment
- Python 3.x, install: `pip install -r requirements.txt`
- Seeds fixed to 42 (`src/utils.py: set_seed`)

## Data
Place the provided files in `data/` (not tracked by git):
`catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`

## Reproduce
```bash
bash run_all.sh
```
Final submission: `outputs/studentID_final.csv`

## Large files
Intermediate files / trained models: <Google Drive link here>

## LLM usage
Prompts and outputs are in `llm_logs/` (GPT-4o mini only, <= 1,000 calls; no review text sent).
