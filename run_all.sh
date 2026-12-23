#!/bin/bash
# Full reproduction: caches, all 960 training runs (about 2 hours on one RTX 4080), evaluation and data properties.
set -e
cd "$(dirname "$0")"
OUT=${FDIAG_OUT:-outputs}
python scripts/prepare_data.py PU
python scripts/prepare_data.py FH
for d in N15toN09 N09toN15; do python scripts/train.py PU $d --reps 5-104; done
for d in LH HL; do python scripts/train.py FH $d --reps 0-9; done
for d in B1_75to120 B1_120to75; do python scripts/train.py LAB $d --reps 0-9; done
python scripts/evaluate.py --pred "$OUT/predictions" --out "$OUT"
for ds in PU FH LAB; do python scripts/data_properties.py $ds --out "$OUT"; done
