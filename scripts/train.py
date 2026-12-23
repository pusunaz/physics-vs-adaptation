"""Trains the four configurations (O, S on or off) of one dataset and direction and stores the target scores with
frozen BN statistics (P_F) and after AdaBN (P_A) in outputs/predictions.

Usage: python scripts/train.py PU N15toN09 --reps 5-104
       python scripts/train.py FH LH --reps 0-9
       python scripts/train.py LAB B1_75to120 --reps 0-9
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fdiag.common import CELLS, set_deterministic   # noqa: E402  (first: CUBLAS_WORKSPACE_CONFIG)
from fdiag import fraunhofer, labeler, paderborn     # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("PU", "FH", "LAB"))
    ap.add_argument("direction")
    ap.add_argument("--reps", required=True, help="split numbers (PU) or seeds (FH, LAB), e.g. 0-9")
    ap.add_argument("--cells", default=",".join(CELLS))
    a = ap.parse_args()
    mod = {"PU": paderborn, "FH": fraunhofer, "LAB": labeler}[a.dataset]
    cells = a.cells.split(",")
    if a.direction not in mod.DIRECTIONS:
        ap.error(f"direction must be one of {list(mod.DIRECTIONS)}")
    if not set(cells) <= set(CELLS):
        ap.error(f"cells must be from {list(CELLS)}")
    set_deterministic()
    lo, hi = map(int, a.reps.split("-"))
    mod.run(a.direction, range(lo, hi + 1), cells)
