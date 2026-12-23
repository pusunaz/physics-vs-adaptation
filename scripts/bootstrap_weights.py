"""Bootstrap weight matrices (5000 replicates + the original sample in row 0) over the target units.

Paderborn: bearings resampled within label strata (one matrix for both directions). Fraunhofer: blocks of 3
consecutive plateaus resampled within level x cycle strata. Labeling machine: sessions resampled within classes.
Usage: python scripts/bootstrap_weights.py [out.npz]   (default results/boot_weights.npz, shipped with the repository)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np   # noqa: E402

NB = 5000


def strat_W(strata, rng):
    strata = np.asarray([str(s) for s in strata]); W = np.zeros((NB + 1, len(strata))); W[0] = 1
    for s in sorted(set(strata)):
        idx = np.where(strata == s)[0]
        d = rng.integers(0, len(idx), size=(NB, len(idx)))
        for k in range(len(idx)):
            np.add.at(W[1:], (np.arange(NB), idx[d[:, k]]), 1)
    return W


def block_W(lv, cy, pl, b, rng):
    W = np.zeros((NB + 1, len(lv))); W[0] = 1
    for L in range(5):
        for c in (0, 1):
            idx = np.where((lv == L) & (cy == c))[0]
            idx = idx[np.argsort(pl[idx])]
            if not len(idx):
                continue
            blk = [idx[i:i + b] for i in range(0, len(idx), b)]
            for r in range(1, NB + 1):
                got = []
                while len(got) < len(idx):
                    got.extend(blk[rng.integers(len(blk))])
                np.add.at(W[r], np.array(got[:len(idx)]), 1)
    return W


def unit_lists():
    from fdiag import fraunhofer as FH, labeler as LB, paderborn as PU
    out = {}
    meta, _, _, codes = PU.load_cache()
    lab = {}
    for src, tgt in PU.DIRECTIONS.values():
        for run in range(5, 105):
            _, te = PU.select(meta, codes, run, src, tgt)
            for i in te:
                lab[str(meta.bearing_id.values[i])] = (int(meta.inner.values[i]), int(meta.outer.values[i]))
    out["PU"] = (sorted(lab), [lab[u] for u in sorted(lab)])
    for d in FH.DIRECTIONS:
        _, tgt = FH.direction_data(d)
        us = sorted(set(tgt["unit_id"]))
        first = {u: np.where(tgt["unit_id"] == u)[0][0] for u in us}
        out[f"FH_{d}"] = (us, [int(tgt["level"][first[u]]) for u in us], [int(tgt["cycle"][first[u]]) for u in us],
                          [float(tgt["plateau"][first[u]]) for u in us])
    S = LB.sessions()
    classes = sorted({s["label"] for s in S})
    for d, (_, tgt) in LB.DIRECTIONS.items():
        lb = {}
        for s in S:                              # target sessions with at least one 1 s window
            L = [len(v) for v in s["sig"].values() if v is not None]
            if s["speed"] == tgt and L and min(L) >= LB.WIN:
                lb[s["sid"]] = classes.index(s["label"])
        ss = sorted(lb)
        out[f"LAB_{d}"] = (ss, [lb[x] for x in ss])
    return out


def build(path):
    rng = np.random.default_rng(20261010)
    U = unit_lists(); arr = {}
    us, st = U["PU"]; arr["PU_units"] = np.array(us); arr["PU_W"] = strat_W(st, rng)
    for d in ("LH", "HL"):
        us, lv, cy, pl = U[f"FH_{d}"]
        arr[f"FH_{d}_units"] = np.array(us); arr[f"FH_{d}_W"] = block_W(np.array(lv), np.array(cy), np.array(pl), 3, rng)
    for d in ("B1_75to120", "B1_120to75"):
        us, yl = U[f"LAB_{d}"]
        arr[f"LAB_{d}_units"] = np.array(us); arr[f"LAB_{d}_W"] = strat_W(yl, rng)
    np.savez_compressed(path, **arr)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "boot_weights.npz"))
