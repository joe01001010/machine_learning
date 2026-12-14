#!/usr/bin/env bash
# Run from the WSL environment containing the controller dependencies.
set -eu
cd -- "$(dirname -- "$0")"
exec "${PYTHON_BIN:-python}" experiment.py \
  --seed-dir calculator_v1 --entrypoint compute.py --test-seed-first \
  --prompt-file calculator_v1_prompt.txt --review-requirements --calculator-basic-reference \
  --shared-endpoint "${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1/chat/completions}" \
  --shared-model "${MODEL_ID:-builder}" --output results/calculator_v1 "$@"
