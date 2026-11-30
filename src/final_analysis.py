"""Final-report tables (Milestone 2 feedback).

Reads <results_dir>/<experiment>/seed_*.json and writes into <results_dir>/final/:

  primary_tradeoff.csv   PRIMARY analysis. For each aggregation rule: clean and
                         attacked macro F1, macro PR-AUC, binary FNR (missed
                         attacks) and FPR (benign false alarms), mean and std
                         over seeds, plus the paired change (attacked - clean,
                         same seed) with its std and 95% t-interval, and the
                         supports (benign / attack rows) behind every rate.
  per_family.csv         per rule, condition and family: support, recall,
                         precision, F1, PR-AUC and share predicted Benign.
  confusion_<exp>.csv    mean confusion matrix over seeds, row-normalized (% of
                         each true family), for every primary condition.
  confusion_fedavg.png   FedAvg clean vs. attacked confusion matrices.
  exclusion.csv          Krum / multi-Krum: how often each client's update was
                         actually EXCLUDED from the average, attacker vs. honest
                         clients (from the kept_clients log; older runs: from the
                         logged Krum ranks, which use the same scores). For
                         trimmed mean: share of each client's coordinates in the
                         trimmed tails. These describe which updates looked
                         atypical; they are not a detection accuracy.
  krum_sweep.csv         EXPLORATORY. multi-Krum with f = 1..4 against 0-3 real
                         attackers (experiments multikrum_f{f}_a{a}): f below,
                         equal to or above the true number of attackers.

Usage:
    python src/final_analysis.py                          # results/, validation
    python src/final_analysis.py --split test             # after --final runs
    python src/final_analysis.py --results-dir results_final --split test
"""

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BENIGN_ID, FAMILIES, load_config, repo_path
from summarize_results import load_runs

RULES = [  # (label, experiment prefix); clean = <prefix>_noniid, attacked = <prefix>_noniid_poisoned
    ("FedAvg", "fedavg"),
    ("Unweighted mean", "mean"),
    ("Trimmed mean", "trimmed"),
    ("Median", "median"),
    ("Krum", "krum"),
    ("Multi-Krum", "multikrum"),
]
REFERENCES = [("Centralized", "centralized"), ("FedAvg, IID", "fedavg_iid")]
PRIMARY = ([e for _, e in REFERENCES]
           + [f"{p}_noniid{s}" for _, p in RULES for s in ("", "_poisoned")])

# Two-sided 95% Student-t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
       9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t95(df):
    if df <= 0:
        return float("nan")
    keys = sorted(T95)
    return T95[max(k for k in keys if k <= df)] if df < 30 else 1.96


def by_seed(runs, exp, split):
    return {s["seed"]: s for s in runs.get(exp, []) if s.get(split)}


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def paired_stats(clean, attacked, key, scale=100.0):
    seeds = sorted(set(clean) & set(attacked))
    d = [scale * (attacked[s][key] - clean[s][key]) for s in seeds]
    m, sd = mean_sd(d)
    half = t95(len(d) - 1) * sd / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"n_pairs": len(d), "delta": m, "delta_sd": sd, "ci_low": m - half, "ci_high": m + half}


def metric(run, split, key):
    return run[split][key]


def primary_tradeoff(runs, split):
    rows = []
    for label, exp in REFERENCES:
        r = by_seed(runs, exp, split)
        if not r:
            continue
        row = {"rule": label, "role": "reference", "n_seeds": len(r)}
        for k in ("macro_f1", "macro_pr_auc", "binary_fnr", "binary_fpr"):
            row[f"clean_{k}"], row[f"clean_{k}_sd"] = mean_sd([100 * x[split][k] for x in r.values()])
        rows.append(row)
    for label, p in RULES:
        c, a = by_seed(runs, f"{p}_noniid", split), by_seed(runs, f"{p}_noniid_poisoned", split)
        if not c or not a:
            continue
        any_run = next(iter(c.values()))[split]
        row = {"rule": label, "role": "primary", "n_seeds": len(set(c) & set(a)),
               "benign_rows": any_run["binary_counts"]["benign"],
               "attack_rows": any_run["binary_counts"]["attack"]}
        for k in ("macro_f1", "macro_pr_auc", "binary_fnr", "binary_fpr"):
            row[f"clean_{k}"], row[f"clean_{k}_sd"] = mean_sd([100 * x[split][k] for x in c.values()])
            row[f"attacked_{k}"], row[f"attacked_{k}_sd"] = mean_sd([100 * x[split][k] for x in a.values()])
            ps = paired_stats({s: x[split] for s, x in c.items()},
                              {s: x[split] for s, x in a.items()}, k)
            for kk in ("delta", "delta_sd", "ci_low", "ci_high"):
                row[f"{k}_{kk}"] = ps[kk]
        rows.append(row)
    return pd.DataFrame(rows)


def per_family(runs, split):
    rows = []
    for label, p in RULES:
        for cond, exp in (("clean", f"{p}_noniid"), ("attacked", f"{p}_noniid_poisoned")):
            r = by_seed(runs, exp, split)
            for fam_id, fam in enumerate(FAMILIES):
                vals = {k: [] for k in ("recall", "precision", "f1", "pr_auc", "pred_benign")}
                support = None
                for x in r.values():
                    pc = x[split]["per_class"][fam]
                    cm = np.asarray(x[split]["confusion_matrix"])
                    support = pc["support"]
                    for k in ("recall", "precision", "f1", "pr_auc"):
                        if pc[k] is not None:
                            vals[k].append(100 * pc[k])
                    if cm[fam_id].sum():
                        vals["pred_benign"].append(100 * cm[fam_id, BENIGN_ID] / cm[fam_id].sum())
                if not r:
                    continue
                row = {"rule": label, "condition": cond, "family": fam, "support": support,
                       "n_seeds": len(r)}
                for k, v in vals.items():
                    row[k], row[f"{k}_sd"] = mean_sd(v)
                rows.append(row)
    return pd.DataFrame(rows)


def mean_confusion(runs, exp, split):
    cms = [np.asarray(x[split]["confusion_matrix"], dtype=float) for x in by_seed(runs, exp, split).values()]
    if not cms:
        return None
    cm = np.mean(cms, axis=0)
    rowsum = cm.sum(axis=1, keepdims=True)
    return pd.DataFrame(100 * cm / np.where(rowsum == 0, 1, rowsum), index=FAMILIES, columns=FAMILIES)


def plot_confusions(mats, titles, path):
    fig, axes = plt.subplots(1, len(mats), figsize=(5.2 * len(mats), 4.6))
    for ax, m, t in zip(np.atleast_1d(axes), mats, titles):
        ax.imshow(m.values, cmap="Greys", vmin=0, vmax=100)
        ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(FAMILIES)), FAMILIES, fontsize=8)
        ax.set_xlabel("Predicted family", fontsize=9)
        ax.set_ylabel("True family", fontsize=9)
        ax.set_title(t, fontsize=10)
        for i in range(len(FAMILIES)):
            for j in range(len(FAMILIES)):
                v = m.values[i, j]
                if v >= 0.5:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 55 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def kept_per_round(run):
    """List of kept-client sets per round for Krum / multi-Krum runs, else None."""
    agg = run.get("aggregation", {})
    if agg.get("rule") not in ("krum", "multi_krum"):
        return None
    m = agg.get("clients_kept")
    out = []
    for h in run.get("history", []):
        if h.get("kept_clients") is not None:
            out.append(set(h["kept_clients"]))
        elif "client_diagnostics" in h and m:
            # Older runs: the logged Krum rank uses the same scores and f as the
            # rule, so the kept clients are those with rank < m.
            out.append({c for c, r in enumerate(h["client_diagnostics"]["krum_rank"]) if r < m})
    return out or None


def exclusion_table(runs):
    rows = []
    for exp, seeds in sorted(runs.items()):
        for run in seeds:
            attackers = set(run.get("attack", {}).get("attackers", []))
            agg = run.get("aggregation", {})
            kept = kept_per_round(run)
            hist = [h for h in run.get("history", []) if "client_diagnostics" in h]
            if kept is not None:
                n = len(hist[0]["client_diagnostics"]["krum_rank"]) if hist else 10
                excl = [np.mean([c not in k for k in kept]) for c in range(n)]
                honest = [excl[c] for c in range(n) if c not in attackers]
                rows.append({"experiment": exp, "seed": run["seed"], "rule": agg["rule"],
                             "krum_f": agg.get("krum_f"), "clients_kept": agg.get("clients_kept"),
                             "attackers": ",".join(map(str, sorted(attackers))) or "-",
                             "measure": "share of rounds excluded",
                             "attacker_mean": float(np.mean([excl[c] for c in attackers])) if attackers else np.nan,
                             "attacker_min": float(min(excl[c] for c in attackers)) if attackers else np.nan,
                             "honest_mean": float(np.mean(honest)), "honest_max": float(max(honest)),
                             "honest_max_client": int(max((c for c in range(n) if c not in attackers),
                                                          key=lambda c: excl[c]))})
            elif agg.get("rule") == "trimmed_mean" and hist:
                n = len(hist[0]["client_diagnostics"]["trimmed_share"])
                share = [float(np.mean([h["client_diagnostics"]["trimmed_share"][c] for h in hist]))
                         for c in range(n)]
                honest = [share[c] for c in range(n) if c not in attackers]
                rows.append({"experiment": exp, "seed": run["seed"], "rule": "trimmed_mean",
                             "attackers": ",".join(map(str, sorted(attackers))) or "-",
                             "measure": "share of coordinates in trimmed tails",
                             "attacker_mean": float(np.mean([share[c] for c in attackers])) if attackers else np.nan,
                             "attacker_min": float(min(share[c] for c in attackers)) if attackers else np.nan,
                             "honest_mean": float(np.mean(honest)), "honest_max": float(max(honest)),
                             "honest_max_client": int(max((c for c in range(n) if c not in attackers),
                                                          key=lambda c: share[c]))})
    return pd.DataFrame(rows)


SWEEP = re.compile(r"^multikrum_f(\d+)_a(\d+)$")


def krum_sweep(runs, split, excl):
    rows = []
    groups = {}
    for exp in runs:
        m = SWEEP.match(exp)
        if m:
            groups[(int(m.group(1)), int(m.group(2)))] = exp
    for (f, a), exp in sorted(groups.items()):
        r = by_seed(runs, exp, split)
        clean = by_seed(runs, groups.get((f, 0), ""), split)
        row = {"krum_f": f, "true_attackers": a, "experiment": exp, "n_seeds": len(r),
               "regime": "clean" if a == 0 else ("f < attackers (under)" if f < a
                                                 else "f = attackers" if f == a
                                                 else "f > attackers (over)")}
        for k in ("macro_f1", "binary_fnr", "binary_fpr"):
            row[k], row[f"{k}_sd"] = mean_sd([100 * x[split][k] for x in r.values()])
            if a and clean:
                ps = paired_stats({s: x[split] for s, x in clean.items()},
                                  {s: x[split] for s, x in r.items()}, k)
                row[f"{k}_delta"], row[f"{k}_delta_sd"] = ps["delta"], ps["delta_sd"]
        e = excl[excl["experiment"] == exp] if not excl.empty else excl
        if not e.empty:
            row["attacker_excluded"] = float(e["attacker_mean"].mean()) if a else np.nan
            row["honest_excluded"] = float(e["honest_mean"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=None)
    parser.add_argument("--results-dir", default=None, help="default: paths.results_dir")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    results_dir = repo_path(args.results_dir or cfg["paths"]["results_dir"])
    runs = load_runs(results_dir) if results_dir.exists() else {}
    if not runs:
        print(f"No results in {results_dir}")
        return
    out = results_dir / "final"
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    suffix = "" if args.split == "val" else "_test"

    pt = primary_tradeoff(runs, args.split)
    if not pt.empty:
        pt.to_csv(out / f"primary_tradeoff{suffix}.csv", index=False)
        cols = ["rule", "n_seeds"] + [c for c in pt.columns if c.endswith(("_delta", "ci_low", "ci_high"))
                                     or (c.startswith(("clean_", "attacked_")) and not c.endswith("_sd"))]
        print(f"\n== Primary comparison ({args.split}; % and paired change in points) ==")
        print(pt[[c for c in cols if c in pt]].to_string(index=False, float_format="%.2f"))
    pf = per_family(runs, args.split)
    if not pf.empty:
        pf.to_csv(out / f"per_family{suffix}.csv", index=False)
    for exp in PRIMARY:
        cm = mean_confusion(runs, exp, args.split)
        if cm is not None:
            cm.to_csv(out / f"confusion_{exp}{suffix}.csv", float_format="%.2f")
    pair = [mean_confusion(runs, e, args.split) for e in ("fedavg_noniid", "fedavg_noniid_poisoned")]
    if all(m is not None for m in pair):
        plot_confusions(pair, ["FedAvg, clean", "FedAvg, attacked"], out / f"confusion_fedavg{suffix}.png")
    excl = exclusion_table(runs)
    if not excl.empty:
        excl.to_csv(out / "exclusion.csv", index=False)
        print("\n== Which updates were excluded / trimmed (attacker vs. honest; mean over seeds) ==")
        print(excl.groupby(["experiment", "measure"])[["attacker_mean", "honest_mean", "honest_max"]]
              .mean().to_string(float_format="%.3f"))
    ks = krum_sweep(runs, args.split, excl)
    if not ks.empty:
        ks.to_csv(out / f"krum_sweep{suffix}.csv", index=False)
        print("\n== Exploratory: multi-Krum f sweep ==")
        print(ks.to_string(index=False, float_format="%.2f"))
    print(f"\nSaved tables in {out}")


if __name__ == "__main__":
    main()
