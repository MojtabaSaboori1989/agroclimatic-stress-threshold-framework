"""Observed vs OOB-predicted yield (1:1 plot) for the selected RF model.

Reviewer request: "a 1:1 scatter plot (observed vs. predicted yields) to better
illustrate the model's predictive accuracy and bias pattern".

What is plotted
* One point = one province-year of Dataset A (the rows the RF is fitted on).
* Observed  = province-level SSA-detrended yield anomaly (t/ha).
* Predicted = out-of-bag (OOB) RF prediction, back-transformed to t/ha with the
              province-specific Detrended_Yield mean/scale. OOB predictions use
              only trees that did not see that row, so they are the same
              predictions behind the OOB R² / RMSE reported in the paper.
* Colour    = regional yield class of that year (Low / Normal / High, Dataset B),
              which makes the bias pattern visible (e.g. Low years over-predicted).
* Lines     = 1:1 line and the least-squares fit (slope < 1 = regression toward the mean).

Plotting/export only: nothing in feature selection, STi/STa or evaluation changes.
The figure can be produced inside the pipeline or afterwards from saved results
(the selected RF is refitted with the saved hyper-parameters and the OOB R² is
checked against the saved value, so the predictions are the original ones).
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config as cfg
from region_order import order_cases

CLASS_COLORS = {"Low": "red", "Normal": "blue", "High": "green"}
CLASS_ORDER = ["Normal", "High", "Low"]          # Low drawn last (on top)
POINT_COLOR = "#2a78d6"
FS_TITLE, FS_PANEL, FS_TICK, FS_LABEL, FS_STATS, FS_LEGEND = 15, 12, 9, 10, 9, 11


# --------------------------------------------------------------------------- #
# predictions
# --------------------------------------------------------------------------- #
def oob_prediction_table(model, std_model: pd.DataFrame, scaler_params: pd.DataFrame,
                         regional: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Province-year table of observed and OOB-predicted detrended yield in t/ha."""
    p_std = np.asarray(model.oob_prediction_, dtype=float)
    if len(p_std) != len(std_model):
        raise ValueError("oob_prediction_ length does not match the modelling rows.")
    sp = scaler_params[scaler_params["Variable"].eq("Detrended_Yield")].drop_duplicates("Province")
    mean = std_model["Province"].astype(str).map(sp.set_index(sp["Province"].astype(str))["Mean"])
    scale = std_model["Province"].astype(str).map(sp.set_index(sp["Province"].astype(str))["Scale"])
    out = std_model[["Province", "Year"]].copy()
    out["Observed_std"] = std_model["Detrended_Yield"].astype(float).to_numpy()
    out["OOB_Predicted_std"] = p_std
    out["Observed"] = out["Observed_std"] * scale.to_numpy() + mean.to_numpy()
    out["OOB_Predicted"] = out["OOB_Predicted_std"] * scale.to_numpy() + mean.to_numpy()
    out["Residual"] = out["OOB_Predicted"] - out["Observed"]          # >0 = over-prediction
    if regional is not None and "Yield_Class" in regional.columns:
        out = out.merge(regional[["Year", "Yield_Class"]], on="Year", how="left")
    return out.reset_index(drop=True)


def obs_pred_stats(tab: pd.DataFrame, oob_r2: Optional[float] = None) -> Dict[str, float]:
    t = tab.dropna(subset=["Observed", "OOB_Predicted"])
    o, p = t["Observed"].to_numpy(float), t["OOB_Predicted"].to_numpy(float)
    slope, intercept = np.polyfit(o, p, 1) if len(t) > 2 else (np.nan, np.nan)
    st = {
        "N": int(len(t)),
        "OOB_R2": float(oob_r2) if oob_r2 is not None else np.nan,   # model.oob_score_ (as reported)
        "r": float(np.corrcoef(o, p)[0, 1]) if len(t) > 2 else np.nan,
        "RMSE": float(np.sqrt(np.mean((p - o) ** 2))),
        "MAE": float(np.mean(np.abs(p - o))),
        "Bias": float(np.mean(p - o)),
        "Slope": float(slope), "Intercept": float(intercept),
    }
    if "Yield_Class" in t.columns:
        for c in ["Low", "Normal", "High"]:
            m = t["Yield_Class"].eq(c)
            st[f"Bias_{c}"] = float(t.loc[m, "Residual"].mean()) if m.any() else np.nan
            st[f"N_{c}"] = int(m.sum())
    return st


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def _draw(ax, tab: pd.DataFrame, st: Dict[str, float], title: str, lim: Optional[Sequence[float]] = None,
          show_ylabel: bool = True, show_xlabel: bool = True):
    t = tab.dropna(subset=["Observed", "OOB_Predicted"])
    if lim is None:
        v = np.r_[t["Observed"], t["OOB_Predicted"]]
        pad = 0.06 * (v.max() - v.min())
        lim = (v.min() - pad, v.max() + pad)
    ax.plot(lim, lim, color="black", ls="--", lw=1.1, zorder=1)
    if bool(getattr(cfg, "RF_OBS_PRED_COLOR_BY_CLASS", False)) and "Yield_Class" in t.columns:
        for c in CLASS_ORDER:
            m = t["Yield_Class"].eq(c)
            ax.scatter(t.loc[m, "Observed"], t.loc[m, "OOB_Predicted"], s=26 if c != "Normal" else 16,
                       color=CLASS_COLORS[c], alpha=0.85 if c != "Normal" else 0.55,
                       edgecolor="white", linewidth=0.5, zorder=3 if c == "Low" else 2)
    else:
        # Province-year rows (Dataset A) carry no class of their own; yield classes
        # are defined on the regional series (Dataset B), so points are not coloured by class.
        ax.scatter(t["Observed"], t["OOB_Predicted"], s=20, color=POINT_COLOR, alpha=0.7,
                   edgecolor="white", linewidth=0.5, zorder=2)
    if np.isfinite(st.get("Slope", np.nan)):
        xx = np.array(lim)
        ax.plot(xx, st["Intercept"] + st["Slope"] * xx, color="#555555", lw=1.4, zorder=2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, pad=2)
    ax.set_title(title, loc="left", fontsize=FS_PANEL, fontweight="bold", pad=3)
    unit = str(getattr(cfg, "YIELD_UNIT", "t/ha"))
    if show_xlabel:
        ax.set_xlabel(f"Observed ({unit})", fontsize=FS_LABEL, labelpad=1)
    if show_ylabel:
        ax.set_ylabel(f"OOB predicted ({unit})", fontsize=FS_LABEL, labelpad=1)
    lines = []
    if np.isfinite(st.get("OOB_R2", np.nan)):
        lines.append(f"OOB R² = {st['OOB_R2']:.2f}")
    lines.append(f"OOB RMSE = {st['RMSE']:.2f} {getattr(cfg, 'YIELD_UNIT', 't/ha')}")
    # Bias, slope and class-wise bias stay in the exported workbook only.
    # Lower-right corner: with predictions compressed toward the mean (slope < 1)
    # this corner (high observed, very low predicted) stays empty, while the
    # upper-left/left side carries the Low-year points that show the bias.
    ax.text(0.97, 0.03, "\n".join(lines), transform=ax.transAxes, va="bottom", ha="right",
            fontsize=FS_STATS, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85), zorder=5)


def _legend(fig):
    h = []
    if bool(getattr(cfg, "RF_OBS_PRED_COLOR_BY_CLASS", False)):
        h += [Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c], markersize=7, label=f"{c}-yield year")
              for c in ["Low", "Normal", "High"]]
    else:
        h.append(Line2D([], [], marker="o", ls="", color=POINT_COLOR, alpha=0.7, markersize=7,
                        label="Province-year (Dataset A)"))
    h += [Line2D([], [], color="black", ls="--", lw=1.1, label="1:1 line"),
          Line2D([], [], color="#555555", lw=1.4, label="Least-squares fit")]
    fig.legend(handles=h, loc="outside lower center", ncol=len(h), frameon=False, fontsize=FS_LEGEND,
               handletextpad=0.4, columnspacing=1.4)


def plot_obs_pred(region: str, tab: pd.DataFrame, st: Dict[str, float], out_path: Path,
                  label: Optional[str] = None, dpi: int = 300) -> Path:
    fig, ax = plt.subplots(figsize=(4.0, 4.6), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.08)
    _draw(ax, tab, st, label or region)
    _legend(fig)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def plot_obs_pred_grid(cases: List[dict], out_path: Path, rows: Optional[List[List[str]]] = None,
                       shared_limits: bool = False, title: Optional[str] = None, dpi: int = 300) -> Path:
    """Small multiples for several experiments.

    cases : list of dicts with keys region, label, table, stats.
    rows  : optional layout, e.g. [["NF","CF","SF","WhF"], ["NNL","ENL","WNL","SNL","WhNL"]];
            default = all experiments in one row.
    """
    by = {c["region"]: c for c in cases}
    rows = rows or [[c["region"] for c in order_cases(cases)]]
    rows = [[r for r in row if r in by] for row in rows]
    rows = [row for row in rows if row]
    ncols = max(len(r) for r in rows)
    lim = None
    if shared_limits:
        v = np.concatenate([np.r_[c["table"]["Observed"], c["table"]["OOB_Predicted"]] for c in cases])
        v = v[np.isfinite(v)]
        pad = 0.05 * (v.max() - v.min())
        lim = (v.min() - pad, v.max() + pad)
    fig = plt.figure(figsize=(2.9 * ncols, 2.95 * len(rows) + 1.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.08, wspace=0.02, hspace=0.04)
    gs = fig.add_gridspec(len(rows), 2 * ncols)      # 2 grid columns per panel -> centred rows
    for i, row in enumerate(rows):
        off = ncols - len(row)
        for j, r in enumerate(row):
            ax = fig.add_subplot(gs[i, off + 2 * j: off + 2 * j + 2])
            c = by[r]
            _draw(ax, c["table"], c["stats"], c.get("label", c["region"]), lim,
                  show_ylabel=(j == 0), show_xlabel=True)
    if title:
        fig.suptitle(title, fontsize=FS_TITLE, fontweight="bold")
    _legend(fig)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# export (used by the pipeline and by the standalone script)
# --------------------------------------------------------------------------- #
def export_and_plot(region: str, model, std_model: pd.DataFrame, scaler_params: pd.DataFrame,
                    regional: Optional[pd.DataFrame], out_dir: Path, label: Optional[str] = None,
                    dpi: int = 300) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tab = oob_prediction_table(model, std_model, scaler_params, regional)
    st = obs_pred_stats(tab, getattr(model, "oob_score_", None))
    with pd.ExcelWriter(out_dir / f"{region}_RF_OOB_observed_vs_predicted.xlsx") as w:
        tab.to_excel(w, sheet_name="Province-year predictions", index=False)
        pd.DataFrame([{"Region": region, **st}]).to_excel(w, sheet_name="Statistics", index=False)
    png = plot_obs_pred(region, tab, st, out_dir / f"{region}_RF_observed_vs_predicted.png", label, dpi)
    return {"region": region, "label": label or region, "table": tab, "stats": st, "png": png}


# --------------------------------------------------------------------------- #
# from saved results (no re-running of feature selection)
# --------------------------------------------------------------------------- #
def _selected_params_and_features(d2: Path, region: str):
    sub = pd.read_excel(d2 / f"{region}_subset_results.xlsx")
    sel = sub[sub["Selected_v18"].astype(str).str.lower().isin(["true", "1"])]
    if sel.empty:
        raise ValueError(f"[{region}] no Selected_v18 row in {region}_subset_results.xlsx")
    row = sel.iloc[0]
    params = ast.literal_eval(str(row["Best_Params"]))
    feats = pd.read_excel(d2 / "feature_set_selection.xlsx", sheet_name="Selected Features").sort_values("Rank")
    return params, feats["Feature"].astype(str).tolist(), float(row.get("OOB R2", np.nan)) if "OOB R2" in row else np.nan


def _rebuild_data_layers_from_master(master_path: Path, region: str):
    """Recompute Dataset A/B in memory with the pipeline's own functions (no RF).

    Bit-exact with the original run; the saved Excel copies are not, and RF
    splits are sensitive to ~1e-15 differences (see ssa_trend docstring)."""
    import tempfile
    import stress_threshold_pipeline as pipe          # lazy: avoids a circular import
    master, _, _ = pipe.read_master_workbook(Path(master_path))
    with tempfile.TemporaryDirectory() as tmp:
        _, _, std_a, scaler, regional = pipe.build_data_layers(master, region, Path(tmp))
    return std_a, scaler, regional


def refit_selected_model_from_saved(case_dir: Path, master_path: Optional[Path] = None):
    """Refit the selected RF exactly as GridSearchCV(refit=True) did (same rows,
    features, hyper-parameters and random_state) to recover oob_prediction_.

    master_path given  -> Dataset A rebuilt from the master workbook (exact).
    master_path absent -> saved Excel copies of Dataset A are used (OOB R² may
                          differ slightly; a warning is printed if it does)."""
    from sklearn.ensemble import RandomForestRegressor
    case_dir = Path(case_dir)
    region = case_dir.name
    d1, d2 = case_dir / "01_data", case_dir / "02_feature_selection"
    if master_path is not None and Path(master_path).exists():
        std_a, scaler, regional = _rebuild_data_layers_from_master(master_path, region)
        source = f"master workbook {Path(master_path).name}"
    else:
        std_a = pd.read_excel(d1 / "DatasetA_province_year_standardized.xlsx")
        scaler = pd.read_excel(d1 / "DatasetA_scaler_parameters.xlsx")
        regional = pd.read_excel(d1 / "DatasetB_regional_weighted_and_yield_classes.xlsx")
        source = "saved Excel copies of Dataset A"
    params, feats, _ = _selected_params_and_features(d2, region)
    rf = RandomForestRegressor(random_state=cfg.RANDOM_STATE, oob_score=True, bootstrap=True,
                               n_jobs=1, **params)            # n_jobs=1 exactly as in fit_tuned_rf
    rf.fit(std_a[feats].astype(float), std_a["Detrended_Yield"].astype(float))
    saved = pd.read_excel(d2 / "selected_model_summary.xlsx")
    saved_r2 = float(saved["Selected_OOB_R2"].iloc[0]) if "Selected_OOB_R2" in saved.columns else np.nan
    if np.isfinite(saved_r2) and abs(rf.oob_score_ - saved_r2) > 1e-9:
        print(f"[{region}] WARNING refitted OOB R² {rf.oob_score_:.6f} != saved {saved_r2:.6f} (data from {source}). "
              "Put the master workbook in master_datasets/ for an exact reproduction.", flush=True)
    else:
        print(f"[{region}] refitted selected RF reproduces the saved OOB R² ({rf.oob_score_:.6f}; data from {source}).",
              flush=True)
    return rf, std_a, scaler, regional


def saved_results_available(case_dir: Path) -> bool:
    c = Path(case_dir)
    return all((c / p).exists() for p in [
        "01_data/DatasetA_province_year_standardized.xlsx", "01_data/DatasetA_scaler_parameters.xlsx",
        "01_data/DatasetB_regional_weighted_and_yield_classes.xlsx",
        f"02_feature_selection/{c.name}_subset_results.xlsx", "02_feature_selection/feature_set_selection.xlsx",
        "02_feature_selection/selected_model_summary.xlsx"])


def load_saved_predictions(case_dir: Path) -> Optional[dict]:
    """Read an already exported prediction workbook (fast path, no refitting)."""
    case_dir = Path(case_dir)
    f = case_dir / "06_rf_observed_vs_predicted" / f"{case_dir.name}_RF_OOB_observed_vs_predicted.xlsx"
    if not f.exists():
        return None
    tab = pd.read_excel(f, sheet_name="Province-year predictions")
    st = pd.read_excel(f, sheet_name="Statistics").iloc[0].drop(labels=["Region"]).to_dict()
    return {"region": case_dir.name, "table": tab, "stats": st, "png": None}


def build_from_saved_results(case_dir: Path, overwrite: bool = False, label: Optional[str] = None,
                             master_path: Optional[Path] = None) -> dict:
    case_dir = Path(case_dir)
    if not overwrite:
        got = load_saved_predictions(case_dir)
        if got is not None:
            got["label"] = label or case_dir.name
            return got
    rf, std_a, scaler, regional = refit_selected_model_from_saved(case_dir, master_path)
    return export_and_plot(case_dir.name, rf, std_a, scaler, regional,
                           case_dir / "06_rf_observed_vs_predicted", label, int(getattr(cfg, "FIGURE_DPI", 300)))


def build_combined_from_saved(results_root: Path, regions: List[str], out_name: str = "RF_observed_vs_predicted_all.png",
                              labels: Optional[Dict[str, str]] = None) -> Optional[Path]:
    """All experiments of one run side by side in ONE row (read from exported workbooks)."""
    labels = labels or {}
    cases = []
    for r in regions:
        got = load_saved_predictions(Path(results_root) / r)
        if got is not None:
            got["label"] = labels.get(r, r)
            cases.append(got)
    if not cases:
        return None
    out = plot_obs_pred_grid(cases, Path(results_root) / out_name, rows=None,
                             shared_limits=bool(getattr(cfg, "RF_OBS_PRED_SHARED_LIMITS", False)),
                             dpi=int(getattr(cfg, "FIGURE_DPI", 300)))
    pd.DataFrame([{"Region": c["region"], **c["stats"]} for c in cases]).to_excel(
        Path(results_root) / "RF_observed_vs_predicted_statistics.xlsx", index=False)
    return out
