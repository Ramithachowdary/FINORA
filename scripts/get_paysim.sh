#!/usr/bin/env bash
# Fetch PaySim (Kaggle ealaxi/paysim1, CC BY-SA 4.0) from a public Hugging Face mirror; no login needed.
set -euo pipefail
OUT=${1:-/workspace/finora_data/paysim.csv}
mkdir -p "$(dirname "$OUT")"
curl -L -o "$OUT" https://huggingface.co/datasets/vitaliy-sharandin/synthetic-fraud-detection/resolve/main/PS_20174392719_1491204439457_log.csv
echo "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b  $OUT" | sha256sum -c -
