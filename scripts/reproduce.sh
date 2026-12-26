#!/usr/bin/env bash
# From a clean clone, inside WSL2 Ubuntu:   uv sync --frozen && bash scripts/reproduce.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for arm in desn gru; do
  uv run --frozen python -m src.main --stage tune --arm $arm
  uv run --frozen python -m src.main --stage final --arm $arm
done
uv run --frozen python scripts/analyze.py
# Optional: the lab repository sums the run times with tools/sum_runtime.py; here the runs are in logs/runs.jsonl.
if [ -f ../../tools/sum_runtime.py ]; then python3 ../../tools/sum_runtime.py "$(basename "$PWD")"; fi