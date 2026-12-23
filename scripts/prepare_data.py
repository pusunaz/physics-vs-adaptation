"""Builds the caches of Paderborn or Fraunhofer under data/<dataset>/cache (the labeling-machine files are read directly).

Usage: python scripts/prepare_data.py PU | FH
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fdiag import fraunhofer, paderborn   # noqa: E402

if __name__ == "__main__":
    {"PU": paderborn, "FH": fraunhofer}[sys.argv[1]].prepare()
