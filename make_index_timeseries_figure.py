"""Build the climate-index time-series figures from EXISTING pipeline results.

No model is refitted: the script only reads the files already written by
run_pipeline.py, so it takes seconds instead of re-running the bootstraps.

Usage (from the package folder):

    python make_index_timeseries_figure.py                      # all experiments in results/
    python make_index_timeseries_figure.py --example NF NNL     # + compact manuscript figure
    python make_index_timeseries_figure.py --example NF NNL --overwrite   # rebuild existing figures

Outputs
    results/<CASE>/05_index_timeseries/<CASE>_selected_index_timeseries.png   (all selected indicators)
    results/<CASE>/05_index_timeseries/<CASE>_selected_index_timeseries_data.xlsx
    results/index_timeseries_all.png                                          (one row per experiment)
    results/index_timeseries_examples.png                                     (with --example)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as cfg
import climate_index_timeseries as cit
from overall_figures import needs_rebuild, record_sources
from region_order import order_regions


load_case = cit.load_saved_case


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(cfg.RESULTS_DIR), help="results folder written by run_pipeline.py")
    ap.add_argument("--cases", nargs="*", help="experiments to plot (default: every folder in results)")
    ap.add_argument("--example", nargs="*", help="experiments for the compact manuscript figure, e.g. NF NNL")
    ap.add_argument("--top", type=int, default=int(getattr(cfg, "INDEX_TIMESERIES_EXAMPLE_TOP_N", 3)),
                    help="number of top SHAP-ranked selected indicators per experiment in the example figure")
    ap.add_argument("--overwrite", action="store_true",
                    help="rebuild figures that already exist (default: keep them)")
    a = ap.parse_args()

    print(f"Plotting module: {Path(cit.__file__).resolve()} | version: {getattr(cit, 'PLOT_VERSION', 'OLD (before 2026-11-19)')}")
    root = Path(a.results)
    dirs = [root / c for c in a.cases] if a.cases else sorted(
        p for p in root.iterdir() if p.is_dir() and cit.saved_results_available(p))
    cases = {}
    for d in dirs:
        c = load_case(d)
        cases[c["region"]] = c
        png = d / "05_index_timeseries" / f"{c['region']}_selected_index_timeseries.png"
        reg_inputs = [d / sub for sub in ("01_data/DatasetB_regional_weighted_and_yield_classes.xlsx",
                                          "02_feature_selection/feature_set_selection.xlsx",
                                          "03_thresholds/STi_STa_summary.xlsx")]
        if not needs_rebuild(png, reg_inputs, a.overwrite):
            print(f"[{c['region']}] up to date -> kept ({png})")
            continue
        out = cit.plot_selected_index_timeseries(
            c["region"], c["regional"], c["raw_a"], c["features"], c["rules"], d / "05_index_timeseries",
            display_label=c["label"], ncols=getattr(cfg, "INDEX_TIMESERIES_NCOLS", None), dpi=cfg.FIGURE_DPI)
        record_sources(png, reg_inputs)
        print(f"[{c['region']}] {out}")

    def _inputs(regs):
        return [root / r / sub for r in regs for sub in (
            "01_data/DatasetB_regional_weighted_and_yield_classes.xlsx",
            "02_feature_selection/feature_set_selection.xlsx", "03_thresholds/STi_STa_summary.xlsx")]

    all_png = root / "index_timeseries_all.png"
    order = order_regions(d.name for d in dirs)          # geographic display order
    if not needs_rebuild(all_png, _inputs(order), a.overwrite):
        print(f"[all] up to date -> kept ({all_png})")
    else:
        out = cit.plot_all_regions_figure([cases[r] for r in order], all_png, dpi=cfg.FIGURE_DPI)
        record_sources(all_png, _inputs(order))
        print(f"[all] {out}")

    ex_png = root / "index_timeseries_examples.png"
    if a.example and not needs_rebuild(ex_png, _inputs(a.example), a.overwrite):
        print(f"[example] up to date -> kept ({ex_png})")
    elif a.example:
        missing = [r for r in a.example if r not in cases]
        for r in missing:
            cases[r] = load_case(root / r)
        out = cit.plot_example_panel_figure([cases[r] for r in a.example], root / "index_timeseries_examples.png",
                                            top_n=a.top, dpi=cfg.FIGURE_DPI)
        record_sources(ex_png, _inputs(a.example))
        print(f"[example] {out}")


if __name__ == "__main__":
    main()
