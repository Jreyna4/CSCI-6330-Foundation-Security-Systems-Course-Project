#!/usr/bin/env bash
# Final-report runs (Milestone 2 feedback). Reuses data/processed and never
# overwrites results/: each step writes to its own results folder.
#
#   1. PRIMARY, frozen: centralized, FedAvg IID and the six rules on Dirichlet
#      clients, clean and attacked, seeds 42-46, settings exactly as in
#      Milestone 2. Evaluated on validation AND, once, on the held-out test
#      files (--final). The validation numbers must match results/ (check 4).
#   2. EXPLORATORY: multi-Krum with f = 1, 2, 3, 4 (it excludes f clients per
#      round) against 0, 1, 2 and 3 real attackers, seeds 42-44, validation only.
#   3. EXPLORATORY: multi-Krum f = 2 with 10 seeds (42-51), validation only,
#      to see how variable it is.
#   4. Tables, plus a check that the primary validation numbers reproduce.
#
# Usage:  caffeinate -i bash scripts/run_final.sh        (about 1.5 hours)
#         STEP=2 bash scripts/run_final.sh                (run one step only)
set -euo pipefail
cd "$(dirname "$0")/.."
FL="python src/run_federated.py"
STEP="${STEP:-all}"
run_step() { [[ "$STEP" == "all" || "$STEP" == "$1" ]]; }

if run_step 1; then
  echo "== 1. primary comparison, frozen, validation + held-out test =="
  P=(--seeds 42 43 44 45 46 --final)
  python src/train_centralized.py --config configs/final.yaml configs/centralized.yaml "${P[@]}"
  for c in fedavg_iid \
           fedavg_noniid fedavg_noniid_poisoned mean_noniid mean_noniid_poisoned \
           trimmed_noniid trimmed_noniid_poisoned median_noniid median_noniid_poisoned \
           krum_noniid krum_noniid_poisoned multikrum_noniid multikrum_noniid_poisoned; do
    $FL --config configs/final.yaml "configs/$c.yaml" "${P[@]}"
  done
fi

if run_step 2; then
  echo "== 2. multi-Krum f sweep (exploratory, validation only) =="
  S=(--seeds 42 43 44)
  for f in 1 2 3 4; do
    $FL --config configs/multikrum_noniid.yaml "${S[@]}" \
        --set paths.results_dir=results_krum_sweep federated.krum_f=$f "experiment=multikrum_f${f}_a0"
    for a in 1 2 3; do
      $FL --config configs/multikrum_noniid_poisoned.yaml "${S[@]}" \
          --set paths.results_dir=results_krum_sweep federated.krum_f=$f attack.num_attackers=$a \
                "experiment=multikrum_f${f}_a${a}"
    done
  done
fi

if run_step 3; then
  echo "== 3. multi-Krum, 10 seeds (exploratory, validation only) =="
  for c in multikrum_noniid multikrum_noniid_poisoned; do
    $FL --config "configs/$c.yaml" --seeds 42 43 44 45 46 47 48 49 50 51 \
        --set paths.results_dir=results_mk_seeds
  done
fi

if run_step 4; then
  echo "== 4. tables =="
  python src/final_analysis.py --results-dir results_final --split val
  python src/final_analysis.py --results-dir results_final --split test
  python src/summarize_results.py --config configs/final.yaml --split test
  python src/error_analysis.py --config configs/final.yaml --split test
  python src/final_analysis.py --results-dir results_krum_sweep
  python src/final_analysis.py --results-dir results_mk_seeds
  python src/check_reproduction.py results results_final
fi
