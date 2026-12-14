"""
scd_paper.compare -- compare two benchmark results files and check the paper's claims.

Typical uses:

    # Does the reproduction match the paper's stored statistics?
    python -m scd_paper.compare PAPER_results.json REPRO_results.json

    # Exact check (same embeddings, recomputed metrics) -- expect zero diffs
    python -m scd_paper.compare PAPER_results.json RECOMPUTED_results.json --exact

Results files are the ``*_results.json`` written by :mod:`scd_paper.analyze`
(``{method: {split: [rep_dict, ...]}}``).

For every method present in both files the per-replicate distributions of the
two headline metrics (Spearman distance correlation and k=50 neighbour overlap,
which the paper calls the Jaccard index) are summarised as mean +/- std, and a
two-sided Welch t-test asks whether the means differ. The "claim" section
checks the paper's statement that SCD has a higher mean than
every other method/hyperparameter setting on both metrics.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy.stats import ttest_ind

METRICS = ("spearman_r", "knn_overlap_k50")

SHORT = {"spearman_r": "spear", "knn_overlap_k50": "knn50"}


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def values(res: dict, method: str, split: str, metric: str) -> np.ndarray:
    reps = res.get(method, {}).get(split, [])
    return np.array([r[metric] for r in reps if r.get("success") and metric in r], dtype=float)


def claim_check(res: dict, split: str, ours: str = "SCD", keep=None) -> dict:
    """Is `ours` strictly best (by mean) on every metric, among methods kept by `keep`?"""
    out = {}
    for m in METRICS:
        means = {k: values(res, k, split, m).mean() for k in res
                 if len(values(res, k, split, m)) and (keep is None or keep(k) or k == ours)}
        if ours not in means:
            out[m] = None
            continue
        rivals = {k: v for k, v in means.items() if k != ours}
        best_rival = max(rivals, key=rivals.get)
        out[m] = dict(ours=means[ours], best_rival=best_rival, rival=rivals[best_rival],
                      ok=bool(means[ours] > rivals[best_rival]))
    return out


def compare(a: dict, b: dict, label_a="A", label_b="B", exact=False, alpha=0.01, file=sys.stdout):
    methods = [m for m in a if m in b]
    splits = [s for s in next(iter(a.values())) if s in next(iter(b.values()))]
    n_flag = 0
    for split in splits:
        print(f"\n=== split: {split}  ({len(methods)} methods in both) ===", file=file)
        hdr = f"{'method':<20}" + "".join(
            f" | {SHORT[m]+' '+label_a:>16} {SHORT[m]+' '+label_b:>16} {'p':>6}" for m in METRICS)
        print(hdr, file=file)
        for meth in methods:
            row = f"{meth:<20}"
            flag = False
            for m in METRICS:
                va, vb = values(a, meth, split, m), values(b, meth, split, m)
                if len(va) == 0 or len(vb) == 0:
                    row += f" | {'n/a':>16} {'n/a':>16} {'':>6}"
                    continue
                if exact:
                    same = len(va) == len(vb) and np.allclose(va, vb, atol=1e-6)
                    p = 1.0 if same else 0.0
                elif abs(va.mean() - vb.mean()) < 1e-6:
                    p = 1.0            # identical up to float noise (e.g. deterministic PCA/Isomap)
                elif va.std() + vb.std() < 1e-9:
                    p = 0.0            # deterministic and different
                else:
                    p = ttest_ind(va, vb, equal_var=False).pvalue
                flag |= p < alpha
                row += (f" | {va.mean():7.3f}±{va.std():.3f}  {vb.mean():7.3f}±{vb.std():.3f}"
                        f" {p:6.3f}")
            n_flag += flag
            print(row + ("   <-- differs" if flag else ""), file=file)
        for lab, res in ((label_a, a), (label_b, b)):
            cc = claim_check(res, split)
            txt = []
            for m, c in cc.items():
                if c is None:
                    txt.append(f"{SHORT[m]}: SCD missing")
                else:
                    txt.append(f"{SHORT[m]}: SCD {c['ours']:.3f} vs best other {c['best_rival']} "
                               f"{c['rival']:.3f} -> {'SCD best' if c['ok'] else 'NOT best'}")
            print(f"  claim [{lab}]  " + " ; ".join(txt), file=file)
    test = "exact match (atol 1e-6)" if exact else f"Welch t-test p<{alpha}"
    print(f"\n{n_flag} method/split rows differ ({test}).", file=file)
    return n_flag


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--labels", nargs=2, default=["paper", "repro"])
    p.add_argument("--exact", action="store_true")
    p.add_argument("--alpha", type=float, default=0.01)
    args = p.parse_args(argv)
    compare(load(args.a), load(args.b), *args.labels, exact=args.exact, alpha=args.alpha)


if __name__ == "__main__":
    main()
