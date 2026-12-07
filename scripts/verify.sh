#!/usr/bin/env bash
# One-command check of the submission.
#
#   1. Runs the test suite (synthetic data, a few seconds to a minute).
#   2. If the processed data and results_final/ are present, re-runs one
#      condition (FedAvg under attack, seed 42; about 30 seconds) into
#      results_verify/ and checks it matches results_final/ exactly
#      (initial-weights hash and validation macro F1, FNR, FPR, PR-AUC).
#      Validation only: the held-out test set is not touched again.
#
# Usage:  bash scripts/verify.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. tests =="
python -m pytest -q

if [[ -d results_final/fedavg_noniid_poisoned && -n "$(ls -A data/processed 2>/dev/null | grep -v .gitkeep)" ]]; then
  echo "== 2. re-run FedAvg under attack, seed 42, and compare =="
  rm -rf results_verify
  python src/run_federated.py --config configs/final.yaml configs/fedavg_noniid_poisoned.yaml \
      --seeds 42 --set paths.results_dir=results_verify
  python src/check_reproduction.py results_final results_verify
else
  echo "== 2. skipped: needs data/processed (src/prepare_data.py) and results_final/ (scripts/run_final.sh) =="
fi
