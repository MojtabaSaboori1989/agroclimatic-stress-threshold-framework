"""Build results/overall_figures/ from EXISTING results (no recomputation).

    python make_overall_figures.py                                  # all experiments, one row
    python make_overall_figures.py --rows NF,CF,SF,WhF NNL,ENL,WNL,SNL,WhNL
    python make_overall_figures.py --overwrite                      # rebuild existing outputs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import config as cfg
import overall_figures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(cfg.RESULTS_DIR))
    ap.add_argument("--rows", nargs="*", help="one comma-separated group of experiments per row (centred)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    root = Path(a.results)
    rows = [r.split(",") for r in a.rows] if a.rows else getattr(cfg, "OVERALL_FIGURE_ROWS", None)
    regions = [c for r in rows for c in r] if rows else sorted(
        p.name for p in root.iterdir() if p.is_dir() and (p / "01_data").exists())
    overall_figures.build_overall_figures(root, regions, overwrite=a.overwrite, rows=rows)


if __name__ == "__main__":
    main()
