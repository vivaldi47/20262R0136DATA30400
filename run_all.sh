#!/usr/bin/env bash
# 전체 파이프라인을 순서대로 실행 (단계가 추가되면 여기에 한 줄씩 추가)
set -e
# python src/bm25.py
# python src/dense.py
# python src/train_ltr.py
# python src/make_submission.py   # -> outputs/studentID_final.csv
echo "TODO: add pipeline steps"
