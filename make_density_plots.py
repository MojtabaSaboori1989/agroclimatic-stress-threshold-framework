"""Re-draw the density (distribution-by-yield-class) plots from EXISTING results.

Nothing is recomputed: no SSA/RF/SHAP/bootstrap/LOYO. The script reads, per experiment,
    01_data/DatasetB_regional_weighted_and_yield_classes.xlsx    (regional series + classes)
    02_feature_selection/feature_set_selection.xlsx             (selected features, SHAP order)
    03_thresholds/STi_STa_summary.xlsx                          (STi, margins, final STa)
and calls the same plotting function as the pipeline
(reporting_manual_style.plot_density_thresholds), so the plots change only where
the plotting code changed (e.g. DENSITY_SHOW_HISTOGRAM_BARS).

If the master workbook is in master_datasets/, Dataset B is rebuilt from it in memory
(cheap: aggregation + SSA detrending only), so values on the 0.5 grid are exactly those
of the original run. Otherwise the saved Excel copy is used.

Usage (from the package folder):
    python make_density_plots.py                      # every experiment in results/
    python make_density_plots.py --cases NF NNL
    python make_density_plots.py --no-master          # use saved Dataset B only

Outputs (overwritten):
    results/<CASE>/03_thresholds/<feature>_density_plot.png
    results/<CASE>/03_thresholds/<CASE>_distribution_by_yield_class_line.png
    results/overall_figures/03_density_by_yield_class_all.png
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

import config as cfg
import reporting_manual_style as manual_report
import climate_index_timeseries as cit
import overall_figures


def _regional_from_master(master_path: Path, region: str) -> pd.DataFrame:
    import stress_threshold_pipeline as pipe
    master, _, _ = pipe.read_master_workbook(master_path)
    with tempfile.TemporaryDirectory() as tmp:
        _, _, _, _, regional = pipe.build_data_layers(master, region, Path(tmp))
    return regional


def redraw_case(case_dir: Path, master_path: Path | None = None) -> Path | None:
    region = case_dir.name
    th_path = case_dir / "03_thresholds" / "STi_STa_summary.xlsx"
    if not th_path.exists():
        print(f"[{region}] no STi_STa_summary.xlsx (LOYO-only run?) -> skipped")
        return None
    th = pd.read_excel(th_path)
    rules = cit.rules_from_threshold_table(th)
    sel = pd.read_excel(case_dir / "02_feature_selection" / "feature_set_selection.xlsx",
                        sheet_name="Selected Features").sort_values("Rank")
    features = sel["Feature"].astype(str).tolist()
    if master_path is not None and Path(master_path).exists():
        regional = _regional_from_master(master_path, region)
        src = f"master {Path(master_path).name}"
    else:
        regional = pd.read_excel(case_dir / "01_data" / "DatasetB_regional_weighted_and_yield_classes.xlsx")
        src = "saved Dataset B"
    out = manual_report.plot_density_thresholds(region, regional, th, rules, case_dir / "03_thresholds",
                                                features, dpi=cfg.FIGURE_DPI)
    print(f"[{region}] density plots redrawn ({len(features)} features; data from {src}): {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(cfg.RESULTS_DIR))
    ap.add_argument("--cases", nargs="*", help="experiments to redraw (default: all in results/)")
    ap.add_argument("--no-master", action="store_true", help="do not rebuild Dataset B from master workbooks")
    a = ap.parse_args()

    # Make sure the updated plotting code is the one actually imported.
    print(f"Using plotting module: {Path(manual_report.__file__).resolve()}")
    print(f"Using config:          {Path(cfg.__file__).resolve()}")
    ver = getattr(manual_report, "DENSITY_PLOT_VERSION", None)
    if ver is None:
        raise SystemExit(
            "ERROR: the imported reporting_manual_style.py is the OLD version (it still draws the histogram "
            "bars). Copy reporting_manual_style.py and config.py from the updated package into the folder "
            "above (or run this script from the updated package folder) and run again.")
    bars = bool(getattr(cfg, "DENSITY_SHOW_HISTOGRAM_BARS", False))
    print(f"Density plot version:  {ver} | histogram bars: {'ON' if bars else 'off'}")
    if bars:
        print("NOTE: DENSITY_SHOW_HISTOGRAM_BARS = True in config.py -> bars are drawn. Set it to False to hide them.")

    root = Path(a.results)
    cases = a.cases or sorted(p.name for p in root.iterdir()
                              if p.is_dir() and (p / "03_thresholds" / "STi_STa_summary.xlsx").exists())
    masters = {}
    if not a.no_master and Path(cfg.MASTER_DIR).exists():
        import stress_threshold_pipeline as pipe
        masters = pipe.discover_masters(cfg.MASTER_DIR)

    done = []
    for r in cases:
        try:
            if redraw_case(root / r, masters.get(r)) is not None:
                done.append(r)
        except Exception as exc:
            print(f"[{r}] WARNING density redraw failed: {exc!r}")

    if done and bool(getattr(cfg, "BUILD_OVERALL_FIGURES", True)):
        spec = [s for s in overall_figures.FIGURE_SPECS if s[0] == "03_density_by_yield_class"]
        overall_figures.build_overall_figures(root, done, overwrite=True, specs=spec)


if __name__ == "__main__":
    main()
