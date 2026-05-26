#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/src/bank_marketing_experiment.py" \
  --data "$ROOT_DIR/dataset/bank-additional/bank-additional-full.csv" \
  --output-dir "$ROOT_DIR/docs/results"

