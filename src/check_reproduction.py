"""Check that re-running a condition reproduces its earlier validation numbers.

Compares every (experiment, seed) present in both results folders: initial
weights hash and validation macro F1 / FNR / FPR / macro PR-AUC.

Usage:
    python src/check_reproduction.py results results_final
"""

import argparse
import json

from common import repo_path

KEYS = ("macro_f1", "binary_fnr", "binary_fpr", "macro_pr_auc")


def load(folder):
    out = {}
    for f in repo_path(folder).glob("*/seed_*.json"):
        r = json.loads(f.read_text())
        out[(r["experiment"], r["seed"])] = r
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args(argv)
    old, new = load(args.old), load(args.new)
    common = sorted(set(old) & set(new))
    if not common:
        print("No (experiment, seed) pairs in both folders.")
        return 1
    worst, bad = 0.0, []
    for key in common:
        a, b = old[key], new[key]
        diffs = [abs(a["val"][k] - b["val"][k]) for k in KEYS
                 if a["val"].get(k) is not None and b["val"].get(k) is not None]
        d = max(diffs) if diffs else 0.0
        worst = max(worst, d)
        same_init = a.get("init_weights_sha256") == b.get("init_weights_sha256")
        if d > args.tol or not same_init:
            bad.append((key, d, same_init))
    print(f"Compared {len(common)} runs; largest validation difference {worst:.2e}.")
    for (exp, seed), d, same_init in bad:
        print(f"  DIFFERENT: {exp} seed {seed}: max diff {d:.4f}, same initial weights: {same_init}")
    if bad:
        return 1
    print("All re-runs reproduce the earlier validation numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
