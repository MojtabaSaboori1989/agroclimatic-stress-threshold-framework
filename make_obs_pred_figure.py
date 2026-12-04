"""1:1 observed vs OOB-predicted yield figures from EXISTING pipeline results.

Feature selection is not re-run. If a case already has the exported prediction
workbook it is simply read; otherwise only the selected RF is refitted from the
saved hyper-parameters (seconds) and its OOB R² is checked against the saved one.

Usage (from the package folder):

    python make_obs_pred_figure.py                                   # every experiment, one row
    python make_obs_pred_figure.py --rows NF,CF,SF,WhF NNL,ENL,WNL,SNL,WhNL
    python make_obs_pred_figure.py --rows NF,CF,SF,WhF NNL,ENL,WNL,SNL,WhNL --shared-limits
    python make_obs_pred_figure.py --overwrite                       # rebuild everything

Outputs
    results/<CASE>/06_rf_observed_vs_predicted/<CASE>_RF_observed_vs_predicted.png / .xlsx
    results/RF_observed_vs_predicted_all.png        combined figure
    results/RF_observed_vs_predicted_statistics.xlsx one row per experiment
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as cfg
import rf_observed_vs_predicted as rop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(cfg.RESULTS_DIR))
    ap.add_argument("--rows", nargs="*", help="layout: one comma-separated group of cases per row")
    ap.add_argument("--shared-limits", action="store_true", help="same axis range in every panel")
    ap.add_argument("--title", default=None)
    ap.add_argument("--overwrite", action="store_true", help="refit/re-plot even if outputs exist")
    a = ap.parse_args()

    root = Path(a.results)
    rows = [r.split(",") for r in a.rows] if a.rows else None
    wanted = [c for r in rows for c in r] if rows else sorted(
        p.name for p in root.iterdir() if p.is_dir() and rop.saved_results_available(p))
    labels = getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {}
    masters = {}
    if Path(cfg.MASTER_DIR).exists():
        import stress_threshold_pipeline as pipe     # only to locate master workbooks
        masters = pipe.discover_masters(cfg.MASTER_DIR)

    cases = []
    for r in wanted:
        d = root / r
        res = rop.build_from_saved_results(d, overwrite=a.overwrite, label=labels.get(r, r),
                                           master_path=masters.get(r))
        png = d / "06_rf_observed_vs_predicted" / f"{r}_RF_observed_vs_predicted.png"
        if a.overwrite or not png.exists():
            rop.plot_obs_pred(r, res["table"], res["stats"], png, res["label"], cfg.FIGURE_DPI)
        cases.append(res)
        s = res["stats"]
        print(f"[{r}] OOB R²={s['OOB_R2']:.3f} RMSE={s['RMSE']:.2f} Bias={s['Bias']:+.2f} "
              f"Slope={s['Slope']:.2f} Bias(Low)={s.get('Bias_Low', float('nan')):+.2f}")

    out = root / "RF_observed_vs_predicted_all.png"
    rop.plot_obs_pred_grid(cases, out, rows=rows, shared_limits=a.shared_limits, title=a.title,
                           dpi=cfg.FIGURE_DPI)
    pd.DataFrame([{"Region": c["region"], **c["stats"]} for c in cases]).to_excel(
        root / "RF_observed_vs_predicted_statistics.xlsx", index=False)
    print(f"[combined] {out}")


if __name__ == "__main__":
    main()
