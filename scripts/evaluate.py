"""AUROC table (Table 2) and effects with 95 % paired bootstrap intervals (Fig. 2) from the stored predictions.

Usage: python scripts/evaluate.py [--pred results/predictions] [--out results]
Writes auroc.json, effects.json and auroc.md. Runs on the CPU in a few seconds.
"""
import argparse
import json
import os
import warnings

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CELLS = ("o0s0", "o1s0", "o0s1", "o1s1")
DIRS = {"PU": ("N15toN09", "N09toN15"), "FH": ("LH", "HL"), "LAB": ("B1_75to120", "B1_120to75")}
REPS = {"PU": [f"run{r}" for r in range(5, 105)], "FH": [f"s{s}" for s in range(10)], "LAB": [f"s{s}" for s in range(10)]}


def wauc(s, pos, W):
    """AUROC of unit scores s for positives pos under each row of bootstrap weights W (row 0 = original sample)."""
    p, q = np.where(pos)[0], np.where(~pos)[0]
    if len(p) == 0 or len(q) == 0:
        return np.full(W.shape[0], np.nan)
    M = (s[p][:, None] > s[q][None]) + 0.5 * (s[p][:, None] == s[q][None])
    wp, wq = W[:, p], W[:, q]; den = wp.sum(1) * wq.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, np.einsum("ri,ij,rj->r", wp, M, wq) / den, np.nan)


def nanmean0(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.array(a, float), 0)


def cmean(x):
    x = np.asarray(x, np.float64)
    return x[0] + (x - x[0]).mean(0)


def unit_auc(ds, z, key, W, col):
    """AUROC (%) over units for one replicate. Paderborn: mean of the inner- and outer-race AUROCs. Fraunhofer: unbalance
    levels 1 to 4 positive. Labeling machine: mean of the one-vs-rest AUROCs of the three fault classes."""
    u = z["unit"].astype(str); us = sorted(set(u)); P = z[key]
    Wc = W[:, [col[x] for x in us]]
    if ds == "PU":
        Pu = np.array([P[u == x].mean(0) for x in us]); Yu = np.array([z["y"][u == x][0] for x in us]).astype(int)
        a = np.mean([wauc(Pu[:, j], Yu[:, j] == 1, Wc) for j in range(2)], 0)
    elif ds == "FH":
        su = np.array([cmean(P[u == x]) for x in us]); y = np.array([z["y"][u == x][0] > 0 for x in us])
        a = wauc(su, y, Wc)
    else:
        Pu = np.array([P[u == x].mean(0) for x in us]); yu = np.array([z["y"][u == x][0] for x in us])
        classes = list(z["classes"].astype(str))
        a = nanmean0([wauc(Pu[:, k], yu == k, Wc) for k in range(len(classes)) if classes[k] != "BL"])
    return a * 100


def auroc(pred, weights):
    """Bootstrap arrays (5001,) per dataset, direction, cell and F / A, plus the mean of the two directions."""
    z = np.load(weights, allow_pickle=True)
    A = {}
    for ds, dirs in DIRS.items():
        for d in dirs:
            key = "PU" if ds == "PU" else f"{ds}_{d}"
            W = z[f"{key}_W"]; col = {u: j for j, u in enumerate(z[f"{key}_units"].astype(str))}
            for cell in CELLS:
                for arm in ("F", "A"):
                    v = [unit_auc(ds, np.load(os.path.join(pred, ds, d, f"{cell}_{r}.npz")), f"P_{arm}", W, col) for r in REPS[ds]]
                    A[ds, d, cell, arm] = nanmean0(v) if ds == "PU" else np.mean(v, 0)   # PU: splits with one class skipped
        for cell in CELLS:
            for arm in ("F", "A"):
                A[ds, "mean", cell, arm] = np.mean([A[ds, d, cell, arm] for d in dirs], 0)
    return A


def effects(A, ds, d):
    a = lambda c, m="F": A[ds, d, c, m]
    E = {"O": 0.5 * ((a("o1s0") - a("o0s0")) + (a("o1s1") - a("o0s1"))),
         "S": 0.5 * ((a("o0s1") - a("o0s0")) + (a("o1s1") - a("o1s0"))),
         "O+S": a("o1s1") - a("o0s0"),
         "OxS": (a("o1s1") - a("o0s1")) - (a("o1s0") - a("o0s0")),
         "AdaBN base": a("o0s0", "A") - a("o0s0"),
         "AdaBN O+S": a("o1s1", "A") - a("o1s1")}
    E["AdaBN x physics"] = E["AdaBN O+S"] - E["AdaBN base"]
    return E


def ci(x):
    lo, hi = np.percentile(x[1:][np.isfinite(x[1:])], [2.5, 97.5])
    return [float(x[0]), float(lo), float(hi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=os.path.join(ROOT, "results", "predictions"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "results", "boot_weights.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    A = auroc(a.pred, a.weights)
    tab = {"|".join(k): ci(v) for k, v in A.items()}
    eff = {f"{ds}|{d}|{k}": ci(v) for ds in DIRS for d in DIRS[ds] + ("mean",) for k, v in effects(A, ds, d).items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump(tab, open(os.path.join(a.out, "auroc.json"), "w"), indent=1)
    json.dump(eff, open(os.path.join(a.out, "effects.json"), "w"), indent=1)
    L = ["| dataset | direction | " + " | ".join(f"{c} {m}" for c in CELLS for m in "FA") + " |", "|---|---|" + "---|" * 8]
    for ds in DIRS:
        for d in DIRS[ds] + ("mean",):
            L.append(f"| {ds} | {d} | " + " | ".join("{:.1f} [{:.0f}, {:.0f}]".format(*tab[f"{ds}|{d}|{c}|{m}"]) for c in CELLS for m in "FA") + " |")
    L += ["", "| dataset | direction | effect | pp [95 % CI] |", "|---|---|---|---|"]
    L += [f"| {k.split('|')[0]} | {k.split('|')[1]} | {k.split('|')[2]} | {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}] |" for k, v in eff.items()]
    open(os.path.join(a.out, "auroc.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
