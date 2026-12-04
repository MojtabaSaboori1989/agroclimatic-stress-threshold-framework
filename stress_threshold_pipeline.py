from __future__ import annotations

import ast
import math
import os
import re
import warnings
import shutil
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from matplotlib.font_manager import FontProperties

from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.preprocessing import StandardScaler
try:
    from pyts.decomposition import SingularSpectrumAnalysis
except ImportError:
    SingularSpectrumAnalysis = None
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
)
from joblib import Parallel, delayed
import joblib

import config as cfg
import reporting_manual_style as manual_report
import climate_index_timeseries as index_ts
import rf_observed_vs_predicted as rf_obs_pred

warnings.filterwarnings("ignore", category=UserWarning)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": True,
    "savefig.dpi": 300,
})
BOLD_FP = FontProperties(family="DejaVu Sans", weight="bold")
np.random.seed(42)


def _reset_pdp_style_like_cf():
    """Reset plotting state so every experiment uses the same PDP style.

    Seaborn's density plotting changes global matplotlib rcParams. Without an
    explicit reset, later regions can silently inherit a different visual style.
    """
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.weight": "normal",
        "axes.unicode_minus": True,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "grid.color": "#b0b0b0",
        "grid.alpha": 1.0,
        "grid.linewidth": 0.5,
    })


ID_COLS = ["Region", "Province", "Year", "Yield", "Harvested_Area"]


def normalized_run_mode() -> str:
    """Return validated run mode: FULL_DATA, NESTED_LOYO or BOTH (FULL_DATA + NESTED_LOYO)."""
    mode = str(getattr(cfg, "RUN_MODE", "BOTH")).strip().upper().replace("-", "_")
    valid = {"FULL_DATA", "NESTED_LOYO", "BOTH"}
    if mode not in valid:
        raise ValueError(
            f"Invalid config.RUN_MODE={mode!r}. Choose one of: FULL_DATA, NESTED_LOYO, BOTH "
            "(BOTH = FULL_DATA + fully nested LOYO)."
        )
    return mode


import threshold_engine as p3e


def _sync_paper3_engine_config():
    """Wire the public config values into the imported Paper-3 helper module."""
    p3e.PV_RESCUE_STEP = float(getattr(cfg, "PV_RESCUE_STEP", 0.05))
    p3e.PV_RESCUE_MAX_FRACTION_TOWARD_SH = float(
        getattr(cfg, "PV_RESCUE_MAX_FRACTION_TOWARD_LOW", 0.50)
    )
    p3e.MIN_ALIGNED_BOOTSTRAP_CROSSINGS = int(
        getattr(cfg, "MIN_ALIGNED_BOOTSTRAP_CROSSINGS", 5)
    )


# =============================================================================
# CLEAN V18 PIPELINE
# Active workflow only:
#   Paper-2 preprocessing/Spearman
#   -> odd-first OOB RMSE/R² practical-equivalence + SHAP-plateau OFS
#   -> PDP/PV/STi candidates from the Paper-3 numerical engine
#   -> v18.5 operational STa selection: >=50% Low support where possible, then
#      maximum class-balanced alignment; genuine two-sided PDPs compare
#      lower-only, upper-only, and lower-OR-upper operational rules
#   -> optional fully nested year-by-year LOYO (RUN_MODE NESTED_LOYO / BOTH)
#   -> current Paper-2 visual/reporting layer.
# =============================================================================



def _reset_pdp_style_like_cf():
    """Reset plotting state so every experiment uses the same PDP style.

    Seaborn's density plotting changes global matplotlib rcParams. Without an
    explicit reset, later regions can silently inherit a different visual style.
    """
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.weight": "normal",
        "axes.unicode_minus": True,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "grid.color": "#b0b0b0",
        "grid.alpha": 1.0,
        "grid.linewidth": 0.5,
    })


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def detect_feature_cols(df: pd.DataFrame) -> List[str]:
    """Detect predictor columns without assuming a country, crop, indicator set or month.

    Users may set ``config.FEATURE_COLUMNS`` explicitly. Otherwise every numeric
    column not reserved for IDs/response/audit is treated as a candidate feature.
    This keeps the package reusable beyond the Finland/Netherlands potato case.
    """
    configured = getattr(cfg, "FEATURE_COLUMNS", None)
    if configured:
        missing = [c for c in configured if c not in df.columns]
        if missing:
            raise ValueError(f"Configured FEATURE_COLUMNS are missing from master: {missing}")
        return list(configured)

    excluded = set(ID_COLS) | set(getattr(cfg, "EXTRA_NON_FEATURE_COLUMNS", ()))
    excluded |= {
        "SSA_Trend_Yield", "Detrended_Yield", "Weighted_Yield",
        "Total_Harvested_Area", "N_Provinces", "P_low", "P_high", "PV",
    }
    out = []
    for c in df.columns:
        if c in excluded or str(c).startswith("_"):
            continue
        ser = pd.to_numeric(df[c], errors="coerce")
        if ser.notna().sum() == df[c].notna().sum() and ser.notna().any():
            out.append(c)
    return out


def experiment_display_label(region: str) -> str:
    mapping = getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {}
    return str(mapping.get(str(region), str(region)))


def _truncate_toward_zero(value: float, decimals: int = 2) -> float:
    factor = 10 ** int(decimals)
    return math.trunc(float(value) * factor) / factor


def rename_feature_for_plot(feature):
    if "precip" in str(feature).lower():
        return str(feature).replace("precip", "P")
    if "temp" in str(feature).lower():
        return str(feature).replace("temp", "T")
    return str(feature)


def get_feature_unit(feature: str):
    overrides = getattr(cfg, "FEATURE_UNIT_OVERRIDES", {}) or {}
    if str(feature) in overrides:
        return str(overrides[str(feature)])
    f = str(feature).lower()
    if any(k in f for k in ["cdd", "cwd", "cfd", "ccd", "csu", "csd", "r10", "r20", "days"]):
        return "day"
    if any(k in f for k in ["rx1", "rx5", "precip", "prcp", "ppt", "rain"]):
        return "mm"
    if any(k in f for k in ["tx", "tn", "tmean", "tmax", "tmin", "temp"]):
        return "°C"
    return None



def _norm_unit_text(unit: str) -> str:
    u = str(unit or "").strip().lower()
    u = u.replace("tonnes", "tonne").replace("tons", "ton")
    u = re.sub(r"\s+", " ", u)
    return u


def _case_code_from_filename(path: Path) -> str:
    """Case/region code = text before the first underscore in filename."""
    stem = Path(path).stem.strip()
    if "_" not in stem:
        raise ValueError(
            f"{Path(path).name}: expected '<CASE>_description.xlsx'; "
            "the text before the first underscore defines the case name."
        )
    case = stem.split("_", 1)[0].strip()
    if not case:
        raise ValueError(f"{Path(path).name}: empty case prefix before first underscore.")
    return case


def read_master_workbook(path: Path):
    """Read one master workbook under the public fixed-unit contract.

    Required units:
      Yield            = t/ha
      Harvested_Area   = ha

    The pipeline performs NO automatic unit conversion.  If an optional
    ``Units`` sheet is present, it is used only to validate the contract.
    """
    case = _case_code_from_filename(path)
    xl = pd.ExcelFile(path)
    master = pd.read_excel(path, sheet_name="Master_Data" if "Master_Data" in xl.sheet_names else 0)

    # Generic master contract. Region/Province labels are optional: when absent,
    # the filename prefix is used as a single case/spatial-unit label. This lets
    # the same workflow accept both province-year panels and ordinary annual
    # single-region/country series without any Finland/Netherlands assumptions.
    required = {"Year", "Yield"} if getattr(cfg, "COUNTRY", None) == "Custom" else {"Year", "Yield", "Harvested_Area"}
    missing = required - set(master.columns)
    if missing:
        raise ValueError(f"{Path(path).name}: missing required master columns: {sorted(missing)}")
    if "Region" not in master.columns:
        master.insert(0, "Region", case)
    if "Province" not in master.columns:
        insert_at = 1 if "Region" in master.columns else 0
        master.insert(insert_at, "Province", case)

    # Numeric validation only. Units are a data-preparation responsibility.
    master["Yield"] = pd.to_numeric(master["Yield"], errors="coerce")
    area_missing = "Harvested_Area" not in master
    if area_missing:
        if getattr(cfg, "COUNTRY", None) != "Custom" or master["Province"].nunique() != 1 or master["Year"].duplicated().any():
            raise ValueError(f"{Path(path).name}: observed Harvested_Area is required when pooling spatial units.")
        # Internal schema compatibility only: missing area remains NaN, not a
        # fabricated hectare value or weight. Single-unit B uses direct values.
        master["Harvested_Area"] = np.nan
    else:
        master["Harvested_Area"] = pd.to_numeric(master["Harvested_Area"], errors="coerce")
    if master["Yield"].isna().any():
        raise ValueError(f"{Path(path).name}: Yield contains missing/non-numeric values; expected t/ha.")
    if not area_missing and (not np.isfinite(master["Harvested_Area"]).all()):
        raise ValueError(f"{Path(path).name}: Harvested_Area contains missing/non-numeric values; expected ha.")
    if (master["Harvested_Area"] <= 0).any():
        raise ValueError(f"{Path(path).name}: Harvested_Area must be positive and expressed in ha.")

    # Optional metadata check. Never convert silently.
    declared = {}
    if "Units" in xl.sheet_names:
        u = pd.read_excel(path, sheet_name="Units")
        if {"Parameter", "Unit"}.issubset(u.columns):
            declared = dict(zip(u["Parameter"].astype(str), u["Unit"].astype(str)))
            y_u = _norm_unit_text(declared.get("Yield", "t/ha"))
            a_u = _norm_unit_text(declared.get("Harvested_Area", "ha")).replace(",", "")
            if y_u not in {"t/ha", "ton/ha", "tonne/ha", "metric ton/ha", "metric tonne/ha"}:
                raise ValueError(
                    f"{Path(path).name}: Units sheet declares Yield={declared.get('Yield')!r}. "
                    "Prepare the master with Yield in t/ha; automatic conversion is intentionally disabled."
                )
            if not area_missing and a_u not in {"ha", "hectare", "hectares"}:
                raise ValueError(
                    f"{Path(path).name}: Units sheet declares Harvested_Area={declared.get('Harvested_Area')!r}. "
                    "Prepare the master with Harvested_Area in ha; automatic conversion is intentionally disabled."
                )

    message = "Master unit contract: Yield=t/ha; Harvested_Area=ha; no automatic conversion."
    if area_missing:
        message = "Master unit contract: Yield=t/ha; area not supplied or used (single unit); no automatic conversion."
    resolved_units = {
        "Yield": "t/ha",
        "Harvested_Area": "not available / not used" if area_missing else "ha",
        "Unit_Metadata_Source": "validated Units sheet" if declared else "fixed public input contract",
        "Case": case,
    }
    return master, resolved_units, message

def build_data_dictionary(master: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Create a compact, shareable description of columns and analysis units."""
    rows = []
    core = {
        "Region": ("identifier", "text", "Case/region label; auto-filled from the filename prefix when absent."),
        "Province": ("identifier", "text", "Province/subregion modelling unit; auto-filled with the case code for single-unit datasets."),
        "Year": ("time", "year", "Calendar/harvest year."),
        "Yield": ("response", str(getattr(cfg, "YIELD_ANALYSIS_UNIT", "t/ha")), "Yield after optional input-unit conversion; detrending uses this canonical unit."),
        "Harvested_Area": ("weight", str(getattr(cfg, "HARVESTED_AREA_ANALYSIS_UNIT", "ha")), "Harvested crop area used as the aggregation weight."),
    }
    no_area = master["Harvested_Area"].isna().all()
    if no_area:
        core["Harvested_Area"] = ("unavailable", "ha (not supplied)", "No observed harvested area supplied. Single-unit analysis does not require area weights.")
    for col in master.columns:
        if col in core:
            role, unit, note = core[col]
        elif col in features:
            role = "predictor"
            unit = get_feature_unit(col) or "user-defined / not inferred"
            note = "Agroclimatic/climate predictor. Set FEATURE_UNIT_OVERRIDES in config.py if inference is not appropriate."
        else:
            role, unit, note = "auxiliary", "", "Additional column not used as a default predictor unless configured."
        rows.append({"Parameter": col, "Role": role, "Unit": unit, "Notes": note})
    rows.extend([
        {"Parameter": "Detrended_Yield", "Role": "derived response", "Unit": str(getattr(cfg, "YIELD_ANALYSIS_UNIT", "t/ha")), "Notes": "Yield minus SSA trend."},
        {"Parameter": "Weighted_Yield", "Role": "derived response", "Unit": str(getattr(cfg, "YIELD_ANALYSIS_UNIT", "t/ha")), "Notes": "Direct annual yield (single unit, no weighting)." if no_area else "Harvested-area-weighted regional/case yield."},
        {"Parameter": "Total_Harvested_Area", "Role": "derived weight summary", "Unit": str(getattr(cfg, "HARVESTED_AREA_ANALYSIS_UNIT", "ha")), "Notes": "Not available; no harvested area supplied." if no_area else "Sum of harvested-area weights for the year."},
    ])
    return pd.DataFrame(rows)


def is_nonneg_feature(feature: str) -> bool:
    explicit = {str(x) for x in (getattr(cfg, "NONNEGATIVE_FEATURES", ()) or ())}
    return str(feature) in explicit or (get_feature_unit(feature) or "").lower() in ("day", "mm")


def _restrict_pdp_to_physical_domain(feature, x_raw, curves_raw):
    """Remove impossible x<0 PDP support for intrinsically non-negative features.

    Per-province standardization followed by pooled back-transformation can
    produce tiny negative x values for count/precipitation indicators.  Those
    values are outside the physical domain and can create a spurious crossing
    just below zero (displayed historically as '-0').  For day/mm indicators
    we interpolate every bootstrap PDP to x=0, discard x<0 support, and perform
    all crossing/STi work on x>=0 only.  Temperature-like predictors are not
    constrained.
    """
    x = np.asarray(x_raw, dtype=float)
    curves = np.asarray(curves_raw, dtype=float)
    if not is_nonneg_feature(feature) or x.size == 0:
        return x, curves, False

    order = np.argsort(x)
    x = x[order]
    curves = curves[:, order]
    tol = 1e-12

    if np.nanmin(x) >= -tol:
        x[np.abs(x) <= tol] = 0.0
        return x, curves, False
    if np.nanmax(x) < 0:
        raise ValueError(f"{feature}: entire PDP grid is below zero although the feature is non-negative.")

    pos = x > tol
    # Interpolate a physically meaningful boundary value at exactly x=0.
    y0 = np.asarray([np.interp(0.0, x, row) for row in curves], dtype=float)
    new_x = np.concatenate(([0.0], x[pos]))
    new_curves = np.column_stack((y0, curves[:, pos]))

    # Guard against duplicate/near-duplicate zero support.
    keep = np.concatenate(([True], np.diff(new_x) > tol))
    new_x = new_x[keep]
    new_curves = new_curves[:, keep]
    return new_x, new_curves, True


def _half_round(x):
    """Round to the operational 0.5 grid: [0,.25)->0, [.25,.75)->.5, [.75,1)->1.

    Uses floor rather than int() so negative temperature-like values are handled
    symmetrically as well.
    """
    if x is None or not np.isfinite(x):
        return np.nan
    x = float(x)
    base = math.floor(x)
    d = x - base
    if d < 0.25:
        return float(base)
    if d < 0.75:
        return float(base) + 0.5
    return float(base + 1)


def _half_round_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").map(_half_round)


def _fmt_half(x):
    if x is None or not np.isfinite(x):
        return ""
    v = _half_round(float(x))
    if abs(v) < 1e-12:
        v = 0.0
    return f"{int(v)}" if abs(v - int(v)) < 1e-9 else f"{v:.1f}"


def _fmt_margin(x, side):
    """Format directional margins without ever emitting '-0' or '+0'."""
    if x is None or not np.isfinite(x):
        return ""
    v = abs(_half_round(float(x)))
    if abs(v) < 1e-12:
        return "0"
    sign = "-" if str(side).lower() == "lower" else "+"
    return sign + _fmt_half(v)


def _nice_half_step(xmin, xmax, target_nticks=6):
    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax <= xmin:
        return None
    raw = (xmax - xmin) / max(3, target_nticks)
    return max(0.5, round(raw * 2) / 2.0)


def _rects_intersect(a, b):
    return not (a[1] < b[0] or a[0] > b[1] or a[3] < b[2] or a[2] > b[3])


def _inflate(rect, fx=0.08, fy=0.25):
    x0, x1, y0, y1 = rect
    dx = (x1 - x0) * fx
    dy = (y1 - y0) * fy
    return (x0 - dx, x1 + dx, y0 - dy, y1 + dy)


def ssa_trend(values: np.ndarray) -> np.ndarray:
    """Historical Paper-2 SSA trend using pyts exactly.

    Exact library behavior matters here: a mathematically equivalent custom SVD
    can differ at ~1e-14 and that is enough to alter deterministic RF bootstrap
    outcomes after standardization.
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n < 5:
        raise ValueError("At least 5 observations are required for SSA detrending.")
    window_size = int(cfg.SSA_WINDOW_FRACTION * n)
    window_size = max(2, min(window_size, n - 1))
    if SingularSpectrumAnalysis is None:
        raise ImportError(
            "Exact historical SSA reproduction requires the 'pyts' package. "
            "Install dependencies with: python -m pip install -r requirements.txt"
        )
    ssa = SingularSpectrumAnalysis(window_size=window_size)
    result = ssa.fit_transform(y.reshape(1, -1))
    if result.ndim == 3:
        comps = [c for c in cfg.SSA_TREND_COMPONENTS if 0 <= c < result.shape[1]]
        if not comps:
            raise ValueError("No valid SSA trend component is available.")
        trend = result[0, comps, :].sum(axis=0)
    elif result.ndim == 2:
        trend = result[0, :]
    else:
        raise ValueError(f"Unexpected SSA output shape: {result.shape}")
    return np.asarray(trend, dtype=float)


def apply_region_province_order(master: pd.DataFrame, region: str) -> pd.DataFrame:
    """Canonicalize Province-Year row order independently of the Excel row order.

    Earlier Paper-2 versions preserved first-appearance/historical province
    blocks. That made deterministic RF bootstrap draws and ordinary K-fold CV
    sensitive to how Province-Year rows happened to be arranged in the input
    workbook. The automatic workflow now uses one canonical order for every
    region: normalized Province name, then Year.

    The ``region`` argument is retained only for API compatibility.
    """
    m = master.copy()
    if "Province" not in m.columns or "Year" not in m.columns:
        raise ValueError("Canonical row ordering requires Province and Year columns.")
    m["_Province_Sort_Key"] = (
        m["Province"].astype(str).str.strip().str.casefold()
    )
    m = (
        m.sort_values(
            ["_Province_Sort_Key", "Year", "Province"],
            kind="mergesort",
        )
        .drop(columns="_Province_Sort_Key")
        .reset_index(drop=True)
    )
    return m


def canonicalize_model_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return a deterministic Province-Year row order for RF/SHAP inputs."""
    out = df.copy()
    if "Province" not in out.columns or "Year" not in out.columns:
        return out.reset_index(drop=True)
    out["_Province_Sort_Key"] = (
        out["Province"].astype(str).str.strip().str.casefold()
    )
    out = (
        out.sort_values(
            ["_Province_Sort_Key", "Year", "Province"],
            kind="mergesort",
        )
        .drop(columns="_Province_Sort_Key")
        .reset_index(drop=True)
    )
    return out


def detrend_by_province(master: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    rows = []
    # sort=False is intentional: RF reproducibility requires historical block order.
    for province, g in master.groupby("Province", sort=False):
        g = g.sort_values("Year", kind="stable").copy()
        if g["Year"].duplicated().any():
            raise ValueError(f"Duplicate years detected for province {province}.")
        if g["Yield"].isna().any():
            raise ValueError(f"Missing Yield values detected for province {province}.")
        trend = ssa_trend(g["Yield"].to_numpy(float))
        g["SSA_Trend_Yield"] = trend
        g["Detrended_Yield"] = g["Yield"].astype(float) - trend
        rows.append(g[["Region", "Province", "Year", "Yield", "Harvested_Area", "SSA_Trend_Yield", "Detrended_Yield"] + features])
    return pd.concat(rows, ignore_index=True)


def weighted_mean(group: pd.DataFrame, value_col: str, weight_col: str = "Harvested_Area") -> float:
    v = pd.to_numeric(group[value_col], errors="coerce")
    w = pd.to_numeric(group[weight_col], errors="coerce")
    mask = v.notna() & w.notna() & (w > 0)
    if not mask.any():
        return np.nan
    return float(np.average(v.loc[mask], weights=w.loc[mask]))


def build_regional_dataset(master: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    records = []
    no_area = master["Harvested_Area"].isna().all()
    if no_area and (getattr(cfg,"COUNTRY",None)!="Custom" or master["Province"].nunique()!=1 or master["Year"].duplicated().any()):
        raise ValueError("Missing area is permitted only for an independent single-unit annual series.")
    if not no_area and (not np.isfinite(master["Harvested_Area"]).all() or (master["Harvested_Area"]<=0).any()):
        raise ValueError("Invalid observed area weights for aggregation.")
    for year, g in master.groupby("Year", sort=True):
        rec = {
            "Year": int(year),
            "Weighted_Yield": float(g["Yield"].iloc[0]) if no_area else weighted_mean(g, "Yield"),
            "Total_Harvested_Area": np.nan if no_area else float(pd.to_numeric(g["Harvested_Area"], errors="coerce").fillna(0).sum()),
            "N_Provinces": int(g["Province"].nunique()),
        }
        for f in features:
            rec[f] = float(g[f].iloc[0]) if no_area else weighted_mean(g, f)
        records.append(rec)
    out = pd.DataFrame(records).sort_values("Year").reset_index(drop=True)
    if out["Weighted_Yield"].isna().any():
        raise ValueError("Regional weighted yield contains missing values.")
    trend = ssa_trend(out["Weighted_Yield"].to_numpy(float))
    out["SSA_Trend_Yield"] = trend
    out["Detrended_Yield"] = out["Weighted_Yield"].astype(float) - trend

    p_low = float(out["Detrended_Yield"].quantile(cfg.LOWER_YIELD_QUANTILE))
    p_high = float(out["Detrended_Yield"].quantile(cfg.UPPER_YIELD_QUANTILE))
    out["Yield_Class"] = "Normal"
    out.loc[out["Detrended_Yield"] <= p_low, "Yield_Class"] = "Low"
    out.loc[out["Detrended_Yield"] >= p_high, "Yield_Class"] = "High"
    normal = out.loc[out["Yield_Class"] == "Normal", "Detrended_Yield"]
    if normal.empty:
        raise ValueError("No Normal regional yield years were identified.")
    pv = float(normal.mean())
    out["P_low"] = p_low
    out["P_high"] = p_high
    out["PV"] = pv
    return out


def standardize_dataset_a(raw: pd.DataFrame, features: List[str]):
    """Standardize each province independently, then pool the rows.

    This reproduces the historical Paper-2 preprocessing exactly. It is
    intentionally NOT a single regional StandardScaler. Weighted_Yield is
    included for audit/reproduction even though it is excluded from RF.
    """
    model_cols = ["Detrended_Yield", "Weighted_Yield"] + features
    work = raw.copy()
    work["Weighted_Yield"] = work["Yield"].astype(float)

    std_blocks = []
    param_rows = []
    for province, g in work.groupby("Province", sort=False):
        g = g.sort_values("Year", kind="stable").copy()
        if g[model_cols].isna().any().any():
            bad = g[model_cols].columns[g[model_cols].isna().any()].tolist()
            raise ValueError(f"Province {province} contains missing modelling values: {bad}")
        scaler = StandardScaler()
        arr = scaler.fit_transform(g[model_cols].astype(float))
        block = g[["Region", "Province", "Year"]].copy()
        block[model_cols] = arr
        std_blocks.append(block)
        for var, mean, scale in zip(model_cols, scaler.mean_, scaler.scale_):
            param_rows.append({
                "Province": province,
                "Variable": var,
                "Mean": float(mean),
                "Scale": float(scale),
            })

    std = pd.concat(std_blocks, ignore_index=True)
    params = pd.DataFrame(param_rows)
    return std, params


def pooled_conversion_stats(nonstd_model: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Historical PDP conversion statistics from pooled nonstandardized Dataset A.

    pandas Series.std() (ddof=1) is intentionally used because the manual code
    used DataFrame/Series .std() rather than StandardScaler.scale_.
    """
    rows = []
    for var in ["Detrended_Yield"] + list(features):
        rows.append({
            "Variable": var,
            "Mean": float(nonstd_model[var].mean()),
            "Scale": float(nonstd_model[var].std()),
        })
    return pd.DataFrame(rows)


def plot_yield_classes(regional: pd.DataFrame, region: str, out_path: Path):
    """Manual-style detrended-yield classification figure used in the paper.

    The title defaults to the short experiment code (e.g. ``SF``), extreme Low
    and High years are annotated by two-digit year, and P10/P90/PV are shown.
    """
    mpl.rcdefaults()
    colors = {"Low": "red", "Normal": "blue", "High": "green"}
    labels = {"Low": "Sh", "Normal": "No", "High": "Bo"}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cls in ["Low", "Normal", "High"]:
        g = regional.loc[regional["Yield_Class"].astype(str).eq(cls)].copy()
        ax.scatter(
            g["Year"], g["Detrended_Yield"], label=labels[cls],
            color=colors[cls], alpha=0.7, s=15,
        )
        if cls in {"Low", "High"}:
            for _, row in g.iterrows():
                ax.text(
                    float(row["Year"]), float(row["Detrended_Yield"]) + 0.02,
                    str(int(row["Year"]))[-2:], fontsize=10, color=colors[cls],
                    ha="center", va="bottom",
                )

    p_low = float(regional["P_low"].iloc[0])
    p_high = float(regional["P_high"].iloc[0])
    pv = float(regional["PV"].iloc[0])
    ax.axhline(p_low, color="black", linestyle="--", label=f"P{100 * cfg.LOWER_YIELD_QUANTILE:g}")
    ax.axhline(p_high, color="gray", linestyle="--", label=f"P{100 * cfg.UPPER_YIELD_QUANTILE:g}")
    ax.axhline(pv, color="blue", linestyle=":", linewidth=2, label="PV")

    pv_show = _truncate_toward_zero(pv, 2)
    ax.text(
        0.02, 0.95, f"PV: {pv_show:.2f}", transform=ax.transAxes,
        fontsize=12, color="blue", fontweight="bold", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.6),
    )

    unit = str(getattr(cfg, "YIELD_UNIT", "")).strip()
    ylabel = f"Detrended Yield ({unit})" if unit else "Detrended Yield"
    ax.set_title(experiment_display_label(region), fontsize=14, fontweight="bold")
    ax.set_xlabel("Year", fontsize=16, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=16, fontweight="bold")
    ax.legend(fontsize=12, title_fontsize=13, loc="upper right", framealpha=0.5)
    ax.grid(alpha=0.3)
    ax.tick_params(axis="both", labelsize=12, width=1.2)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    fig.subplots_adjust(left=0.1, right=0.85, top=0.92, bottom=0.12)
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=cfg.FIGURE_DPI, bbox_inches="tight")
    # Also save a self-describing filename while retaining the historical path.
    named = out_path.parent / f"{region}_detrended_yield_classification.png"
    if named.resolve() != out_path.resolve():
        fig.savefig(named, dpi=cfg.FIGURE_DPI, bbox_inches="tight")
    if cfg.SHOW_FIGURES:
        plt.show()
    plt.close(fig)
    return out_path


def _square_to_condensed(square: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(square.shape[0], 1)
    return square[iu]


def filter_collinearity(raw: pd.DataFrame, features: List[str]):
    X = raw[features].copy()
    y = raw["Detrended_Yield"].astype(float)
    abs_corr = pd.DataFrame(index=features, columns=features, dtype=float)
    pvals = pd.DataFrame(index=features, columns=features, dtype=float)
    for i, a in enumerate(features):
        for j, b in enumerate(features):
            if j < i:
                abs_corr.loc[a, b] = abs_corr.loc[b, a]
                pvals.loc[a, b] = pvals.loc[b, a]
                continue
            if a == b:
                abs_corr.loc[a, b] = 1.0
                pvals.loc[a, b] = 0.0
                continue
            xy = pd.concat([X[a], X[b]], axis=1).dropna()
            if (len(xy) < cfg.MIN_SPEARMAN_PERIODS
                    or xy.iloc[:, 0].nunique(dropna=True) < 2
                    or xy.iloc[:, 1].nunique(dropna=True) < 2):
                rho, p = 0.0, np.nan
            else:
                rho, p = spearmanr(xy.iloc[:, 0], xy.iloc[:, 1])
                rho = 0.0 if not np.isfinite(rho) else float(rho)
                p = np.nan if not np.isfinite(p) else float(p)
            abs_corr.loc[a, b] = abs(rho)
            abs_corr.loc[b, a] = abs(rho)
            pvals.loc[a, b] = p
            pvals.loc[b, a] = p

    dist = 1.0 - abs_corr.values.astype(float)
    np.fill_diagonal(dist, 0.0)
    dist[~np.isfinite(dist)] = 1.0
    if len(features) == 1:
        labels = np.array([1])
    else:
        Z = linkage(_square_to_condensed(dist), method=cfg.LINKAGE_METHOD)
        labels = fcluster(Z, t=(1 - cfg.COLLINEARITY_ABS_RHO), criterion="distance")

    clusters: Dict[int, List[str]] = {}
    for f, lab in zip(features, labels):
        clusters.setdefault(int(lab), []).append(f)

    def parse_tag_month(f):
        m = re.match(r"^(RX1day|RX5day|CWD)_(\d{1,2})$", f, flags=re.I)
        return (m.group(1), int(m.group(2))) if m else (None, None)

    shortlist, audit = [], []
    for cid, feats in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True):
        stats = []
        for f in feats:
            xy = pd.concat([X[f], y], axis=1).dropna()
            if (len(xy) >= cfg.MIN_SPEARMAN_PERIODS
                    and xy.iloc[:, 0].nunique(dropna=True) >= 2
                    and xy.iloc[:, 1].nunique(dropna=True) >= 2):
                rho, p = spearmanr(xy.iloc[:, 0], xy.iloc[:, 1])
                rho = float(rho) if np.isfinite(rho) else np.nan
                p = float(p) if np.isfinite(p) else np.nan
            else:
                rho, p = np.nan, np.nan
            stats.append((f, rho, p, len(xy)))

        months_rx1, months_rx5, months_cwd = set(), set(), set()
        for f in feats:
            tag, mon = parse_tag_month(f)
            if tag and tag.lower() == "rx1day": months_rx1.add(mon)
            if tag and tag.lower() == "rx5day": months_rx5.add(mon)
            if tag and tag.lower() == "cwd": months_cwd.add(mon)
        drop = set()
        rules = []
        for m in sorted((months_rx5 | months_cwd) & months_rx1):
            for f, *_ in stats:
                tag, mon = parse_tag_month(f)
                if tag and tag.lower() == "rx1day" and mon == m:
                    drop.add(f)
            rules.append(f"prefer_RX5day_or_CWD_over_RX1day_month_{m}")

        pool = [t for t in stats if t[0] not in drop] or stats
        pool = sorted(pool, key=lambda t: (
            np.inf if not np.isfinite(t[2]) else t[2],
            -(abs(t[1]) if np.isfinite(t[1]) else -np.inf),
            -t[3],
            t[0],
        ))
        winner = pool[0][0]
        shortlist.append(winner)
        for f, rho, p, n in stats:
            audit.append({
                "Cluster": cid,
                "Feature": f,
                "N": n,
                "Spearman_Rho_with_Yield": rho,
                "Spearman_P_with_Yield": p,
                "Dropped_by_Preference_Rule": f in drop,
                "Rules": "; ".join(rules),
                "Selected": f == winner,
            })
    return shortlist, pd.DataFrame(audit), abs_corr, pvals


def plot_corr_heatmap(abs_corr: pd.DataFrame, region: str, path: Path):
    arr = abs_corr.to_numpy(float)
    mask = np.triu(np.ones_like(arr, dtype=bool), k=1)
    shown = np.ma.array(arr, mask=mask)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(shown, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(abs_corr.columns)))
    ax.set_xticklabels(abs_corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(abs_corr.index)))
    ax.set_yticklabels(abs_corr.index, fontsize=7)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if j <= i and arr[i, j] >= cfg.COLLINEARITY_ABS_RHO:
                ax.text(j, i, f"{arr[i,j]:.2f}" if arr[i,j] < .999 else "1", ha="center", va="center", fontsize=6)
    ax.set_title(region, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=cfg.FIGURE_DPI, bbox_inches="tight")
    if cfg.SHOW_FIGURES: plt.show()
    plt.close(fig)


def true_oob_metrics(model, std_model: pd.DataFrame, province_scaler_params: pd.DataFrame):
    """Calculate OOB metrics from model.oob_prediction_.

    OOB_RMSE/OOB_MAE/OOB_Bias are converted row-by-row to original yield units
    using the province-specific Detrended_Yield scale. This corrects the
    historical script, which labelled in-sample prediction error as OOB RMSE.
    """
    p = np.asarray(model.oob_prediction_, dtype=float)
    y = std_model["Detrended_Yield"].to_numpy(float)
    scale_map = (
        province_scaler_params.loc[province_scaler_params["Variable"].eq("Detrended_Yield"), ["Province", "Scale"]]
        .drop_duplicates("Province")
        .set_index("Province")["Scale"]
        .to_dict()
    )
    scales = std_model["Province"].astype(str).map(scale_map).to_numpy(float) if "Province" in std_model.columns else None
    if scales is None or np.isnan(scales).any():
        raise ValueError("Province-specific Detrended_Yield scales are unavailable for true OOB metrics.")
    mask = np.isfinite(p) & np.isfinite(y) & np.isfinite(scales)
    if not mask.any():
        return {"OOB_R2": np.nan, "OOB_RMSE": np.nan, "OOB_MAE": np.nan, "OOB_Bias": np.nan}
    err_original = (p[mask] - y[mask]) * scales[mask]
    return {
        "OOB_R2": float(model.oob_score_),
        "OOB_RMSE": float(np.sqrt(np.mean(err_original ** 2))),
        "OOB_MAE": float(np.mean(np.abs(err_original))),
        "OOB_Bias": float(np.mean(err_original)),
    }


def shap_ranking(model, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP ranking plus deterministic row-bootstrap uncertainty for rank plateaus.

    The fitted RF is not re-trained in these inexpensive bootstrap replicates.
    Instead, rows of the already-computed absolute SHAP matrix are resampled to
    quantify uncertainty in mean absolute SHAP importance. This is used only to
    avoid cutting an OOB-equivalent feature set through an indistinguishable
    adjacent SHAP-importance plateau.
    """
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[0]
    arr = np.asarray(sv, float)
    if arr.ndim == 3:
        arr = arr[..., 0]
    abs_arr = np.abs(arr)
    imp = np.nanmean(abs_arr, axis=0)

    b = int(getattr(cfg, "SHAP_IMPORTANCE_BOOTSTRAPS", 500))
    ci = float(getattr(cfg, "SHAP_IMPORTANCE_CI", 0.95))
    lo_q = max(0.0, (1.0 - ci) / 2.0)
    hi_q = min(1.0, 1.0 - lo_q)
    lower = np.full(abs_arr.shape[1], np.nan, dtype=float)
    upper = np.full(abs_arr.shape[1], np.nan, dtype=float)
    if b > 0 and len(abs_arr) > 1:
        rng = np.random.default_rng(int(cfg.RANDOM_STATE) + 731_111)
        boot = np.empty((b, abs_arr.shape[1]), dtype=float)
        for i in range(b):
            idx = rng.integers(0, len(abs_arr), len(abs_arr))
            boot[i, :] = np.nanmean(abs_arr[idx, :], axis=0)
        lower = np.nanquantile(boot, lo_q, axis=0)
        upper = np.nanquantile(boot, hi_q, axis=0)

    out = pd.DataFrame({
        "Feature": X.columns,
        "Importance": imp,
        "Mean_Abs_SHAP": imp,
        "SHAP_CI_Lower": lower,
        "SHAP_CI_Upper": upper,
    })
    out = out.sort_values(by="Importance", ascending=False, kind="mergesort").reset_index(drop=True)
    out["SHAP_Rank"] = np.arange(1, len(out) + 1)
    return out


def _shap_ci_overlap(a: pd.Series, b: pd.Series) -> bool:
    vals = [a.get("SHAP_CI_Lower"), a.get("SHAP_CI_Upper"),
            b.get("SHAP_CI_Lower"), b.get("SHAP_CI_Upper")]
    if not all(pd.notna(v) and np.isfinite(float(v)) for v in vals):
        return False
    return max(float(vals[0]), float(vals[2])) <= min(float(vals[1]), float(vals[3]))


def _shap_plateau_spans(ranking: pd.DataFrame, start_rank: int, end_rank: int) -> bool:
    """True only when every adjacent SHAP CI overlaps from start through end."""
    if end_rank <= start_rank:
        return True
    by_rank = ranking.set_index("SHAP_Rank")
    for r in range(int(start_rank), int(end_rank)):
        if r not in by_rank.index or (r + 1) not in by_rank.index:
            return False
        if not _shap_ci_overlap(by_rank.loc[r], by_rank.loc[r + 1]):
            return False
    return True

def entropy_weights(benefits: np.ndarray) -> np.ndarray:
    X = np.asarray(benefits, float)
    n, m = X.shape
    if n <= 1: return np.full(m, 1/m)
    div = np.zeros(m)
    eps = 1e-12
    for j in range(m):
        col = np.where(np.isfinite(X[:,j]), X[:,j], 0.0)
        s = col.sum()
        if s <= eps: continue
        p = col/s
        nz = p > eps
        ent = -np.sum(p[nz]*np.log(p[nz]))/np.log(n)
        div[j] = max(0.0, 1-ent)
    return div/div.sum() if div.sum() > eps else np.full(m, 1/m)


def scaler_dict(params: pd.DataFrame) -> Dict[str, Tuple[float,float]]:
    return {str(r.Variable): (float(r.Mean), float(r.Scale)) for _, r in params.iterrows()}


def calculate_pdp(model, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    arr = X.to_numpy(float)
    idx = list(X.columns).index(feature)
    n = len(X); ng = len(grid)
    big = np.tile(arr, (ng, 1))
    big[:, idx] = np.repeat(grid, n)
    pred = model.predict(pd.DataFrame(big, columns=X.columns))
    return pred.reshape(ng, n).mean(axis=1)


def plot_pdp_thresholds(region, th, pdp, path, selected_features=None, ranking=None, subset_results=None):
    """Reproduce the manual Paper-2 PDP visual grammar and horizontal stitch.

    The numerical PDP/STi/M values come from the automatic pipeline, but the
    individual-panel layout, annotation placement, fonts, colors, legend, and
    final stitched `combined_plots_horizontal_<REGION>.png` follow the manual
    code as closely as possible.
    """
    # IMPORTANT: density plots call seaborn.set_style(), which mutates global
    # matplotlib state. Reset here so all experiments are visually identical.
    _reset_pdp_style_like_cf()

    feats = list(selected_features or [f for f in th.Feature.unique() if f in set(pdp.Feature)])
    if not feats:
        return None

    pdp_paths = []
    for feature_index, feature in enumerate(feats):
        d = pdp[pdp["Feature"].astype(str).eq(str(feature))].sort_values("X").copy()
        if d.empty:
            continue

        x = d["X"].to_numpy(float)
        y = d["PDP_Yield"].to_numpy(float)
        lo = d["PDP_CI_Lower"].to_numpy(float)
        hi = d["PDP_CI_Upper"].to_numpy(float)
        rows = th[(th["Feature"].astype(str).eq(str(feature))) & th["Status"].eq("OK")].copy()
        pv = float(d["Effective_PV"].iloc[0]) if "Effective_PV" in d else float(d["Original_PV"].iloc[0])

        # Same manual geometry.
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(x, y, color="blue", lw=1.5, label="PDP mean")
        ax.fill_between(x, lo, hi, color="blue", alpha=0.30, label="95% CI")
        ax.grid(True, linewidth=0.5)

        step = _nice_half_step(float(np.nanmin(x)), float(np.nanmax(x)), target_nticks=6)
        if step is not None:
            ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))

        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontproperties(BOLD_FP)
            t.set_fontsize(18)

        y_range = float(np.nanmax(y) - np.nanmin(y))
        if not np.isfinite(y_range) or y_range <= 0:
            y_range = 0.08
        tube = 0.06 * y_range if y_range > 0 else 0.08

        x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
        y_min = float(min(np.nanmin(lo), pv - 2 * tube)) if np.isfinite(lo).any() else float(min(np.nanmin(y), pv - 2*tube))
        y_max = float(max(np.nanmax(hi), pv + 2 * tube)) if np.isfinite(hi).any() else float(max(np.nanmax(y), pv + 2*tube))
        xrange_full = max(1e-12, x_max - x_min)
        yrange_full = max(1e-12, y_max - y_min)
        placed_rects = []

        def est_text_rect(text):
            try:
                txt = ax.text(
                    0, 0, text, fontproperties=BOLD_FP,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0),
                )
                fig.canvas.draw()
                bbox = txt.get_window_extent(renderer=fig.canvas.get_renderer())
                inv = ax.transData.inverted()
                x0, yy0 = inv.transform((bbox.x0, bbox.y0))
                x1, yy1 = inv.transform((bbox.x1, bbox.y1))
                txt.remove()
                w = abs(x1 - x0) + 0.10 * xrange_full
                h = abs(yy1 - yy0)
                return max(0.06 * xrange_full, w), max(1.8 * tube, h)
            except Exception:
                longest = max(len(line) for line in text.split("\n"))
                w = max(0.065 * xrange_full, 0.018 * xrange_full * longest) + 0.10 * xrange_full
                return w, 1.8 * tube

        def clamp(cx, cy, w, h):
            rx0, rx1 = cx - w/2, cx + w/2
            ry0, ry1 = cy - h/2, cy + h/2
            pad_x, pad_y = 0.01*xrange_full, 0.01*yrange_full
            if rx0 < x_min + pad_x:
                shift = (x_min + pad_x) - rx0
                rx0 += shift; rx1 += shift; cx += shift
            if rx1 > x_max - pad_x:
                shift = rx1 - (x_max - pad_x)
                rx0 -= shift; rx1 -= shift; cx -= shift
            if ry0 < y_min + pad_y:
                shift = (y_min + pad_y) - ry0
                ry0 += shift; ry1 += shift; cy += shift
            if ry1 > y_max - pad_y:
                shift = ry1 - (y_max - pad_y)
                ry0 -= shift; ry1 -= shift; cy -= shift
            return (rx0, rx1, ry0, ry1), cx, cy

        def intersects_any(rect):
            return any(_rects_intersect(_inflate(rect), r) for r in placed_rects)

        rows = rows.sort_values(["STi", "Direction"], kind="stable").reset_index(drop=True)
        for j, (_, r) in enumerate(rows.iterrows(), start=1):
            sti = float(r["STi"])
            ml = float(r.get("M_Lower", np.nan))
            mu = float(r.get("M_Upper", np.nan))
            ax.axvline(sti, color="red", linestyle="--", lw=1.8)

            if np.isfinite(ml) and np.isfinite(mu) and (ml > 0 or mu > 0):
                xL, xR = sti - ml, sti + mu
                if is_nonneg_feature(feature):
                    xL = max(0.0, xL)
                mask = (x >= xL) & (x <= xR)
                if mask.any():
                    xs = x[mask]
                    ys = y[mask]
                    if xs.size > 1:
                        ax.fill_between(
                            xs, ys - 0.06*y_range, ys + 0.06*y_range,
                            color="grey", alpha=0.70, zorder=1,
                        )

            text = f"$\\mathbf{{ST_i}}$: {_fmt_half(sti)}\nM: {_fmt_margin(ml, 'lower')} , {_fmt_margin(mu, 'upper')}"
            w_est, h_est = est_text_rect(text)
            y_above = pv + 0.25*y_range
            y_below = pv - 0.25*y_range
            prefer_above = (j % 2 == 1)
            sides = [y_above, y_below] if prefer_above else [y_below, y_above]
            dxs = [0.0, 0.6*w_est, -0.6*w_est, 1.1*w_est, -1.1*w_est]
            tiers = [0, 1, -1, 2, -2, 3, -3]
            tier_gap = 1.1*h_est

            placed = False
            for anchor_y in sides:
                for tier in tiers:
                    cy_try = anchor_y + tier*tier_gap
                    for dx in dxs:
                        cx_try = sti + dx
                        rect_try, cx_c, cy_c = clamp(cx_try, cy_try, w_est, h_est)
                        if intersects_any(rect_try):
                            continue
                        ax.annotate(
                            text, xy=(sti, pv), xytext=(cx_c, cy_c),
                            ha="center", va="center", fontproperties=BOLD_FP,
                            fontsize=14, color="black",
                            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, linewidth=1.0),
                            arrowprops=dict(arrowstyle="->", lw=1.1, alpha=0.85, color="black"),
                        )
                        placed_rects.append(_inflate(rect_try))
                        placed = True
                        break
                    if placed:
                        break
                if placed:
                    break

            if not placed:
                cx_f = np.clip(sti + 1.6*w_est, x_min + 0.02*xrange_full, x_max - 0.02*xrange_full)
                cy_f = np.clip(y_above + tier_gap, y_min + 0.02*yrange_full, y_max - 0.02*yrange_full)
                rect_fb, cx_f, cy_f = clamp(cx_f, cy_f, w_est, h_est)
                ax.annotate(
                    text, xy=(sti, pv), xytext=(cx_f, cy_f),
                    ha="center", va="center", fontproperties=BOLD_FP,
                    fontsize=14, color="black",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, linewidth=1.0),
                    arrowprops=dict(arrowstyle="->", lw=1.1, alpha=0.85, color="black"),
                )
                placed_rects.append(_inflate(rect_fb))

        # Manual code shows the legend only on the first PDP panel.
        if feature_index == 0:
            legend_handles = [
                Line2D([0], [0], color="blue", lw=2, label="PDP mean"),
                Patch(facecolor="blue", alpha=0.30, edgecolor="none", label="95% CI"),
                Line2D([0], [0], color="red", lw=2, linestyle="--", label=r"$\mathbf{ST_i}$"),
                Patch(facecolor="grey", alpha=0.70, edgecolor="none", label="M (−,+)"),
                Line2D([0], [0], color="green", lw=2, linestyle="--", label=f"PV: {pv:.2f}"),
            ]
            ax.legend(
                handles=legend_handles, loc="best", fontsize=20,
                frameon=True, edgecolor="black", facecolor="white",
                framealpha=0.6, borderpad=0.3, labelspacing=0.5,
                handlelength=1.0, handletextpad=1.0,
                prop={"size":20, "weight":"bold"},
            )

        ax.axhline(y=pv, color="green", linestyle="--", linewidth=2, alpha=0.8)
        unit = get_feature_unit(feature)
        renamed = rename_feature_for_plot(feature)
        ax.set_xlabel(f"{renamed} ({unit})" if unit else renamed, fontproperties=BOLD_FP, fontsize=24)
        if feature_index == 0:
            ax.set_ylabel("Detrended Yield (ton/ha)", fontproperties=BOLD_FP, fontsize=24)
        if is_nonneg_feature(feature):
            ax.set_xlim(left=0)

        fig.canvas.draw()
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontproperties(BOLD_FP)
            lbl.set_fontsize(18)
        ax.xaxis.get_offset_text().set_fontproperties(BOLD_FP)
        ax.yaxis.get_offset_text().set_fontproperties(BOLD_FP)
        fig.tight_layout(pad=0.15)

        panel = path.parent / f"{region}_pdp_{renamed}_with_thresholds.png"
        fig.savefig(panel, dpi=cfg.FIGURE_DPI)
        if getattr(cfg, "SAVE_PDP_PICKLES", False):
            with open(path.parent / f"{region}_pdp_{renamed}_with_thresholds.pkl", "wb") as f:
                pickle.dump(fig, f)
        plt.close(fig)
        pdp_paths.append(panel)

    # Exact manual-style horizontal stitch.
    shap_path = path.parent.parent / "02_feature_selection" / "selected_SHAP_feature_importance.png"
    if not shap_path.exists():
        raise FileNotFoundError(f"SHAP bar image not found at {shap_path}")

    img_left = mpimg.imread(shap_path)
    cols = len(pdp_paths) + 1
    fig, axs = plt.subplots(1, cols, figsize=(4.2*cols, 5.8), gridspec_kw={"wspace":0.002})
    if cols == 1:
        axs = [axs]
    axs[0].imshow(img_left)
    axs[0].axis("off")
    for j, pth in enumerate(pdp_paths, 1):
        if pth.exists():
            axs[j].imshow(mpimg.imread(pth))
        else:
            axs[j].text(
                0.5, 0.5, f"Missing:\n{pth.name}", ha="center", va="center",
                fontproperties=BOLD_FP, fontsize=12,
            )
        axs[j].axis("off")
    plt.tight_layout(pad=0.05)
    combined = path.parent / f"combined_plots_horizontal_{region}.png"
    fig.savefig(combined, bbox_inches="tight", dpi=cfg.FIGURE_DPI)
    plt.close(fig)

    if Path(combined).resolve() != Path(path).resolve():
        shutil.copy2(combined, path)
    return combined


def feature_rule_hit(value, rule: Dict[str,float]) -> bool:
    """Apply operational STa rules on the same 0.5 grid used to derive STa."""
    if pd.isna(value):
        return False
    v = _half_round(float(value)) if bool(getattr(cfg, "ROUND_FEATURE_VALUES_FOR_STA", True)) else float(value)
    hit = False
    if "lower" in rule:
        thr = _half_round(float(rule["lower"])) if bool(getattr(cfg, "ROUND_FEATURE_VALUES_FOR_STA", True)) else float(rule["lower"])
        hit = hit or v <= thr
    if "upper" in rule:
        thr = _half_round(float(rule["upper"])) if bool(getattr(cfg, "ROUND_FEATURE_VALUES_FOR_STA", True)) else float(rule["upper"])
        hit = hit or v >= thr
    return bool(hit)


def build_data_layers(master: pd.DataFrame, region: str, out_dir: Path):
    features=detect_feature_cols(master)
    if len(features) < 2:
        raise ValueError(f"[{region}] Fewer than two numeric predictor columns were detected. "
                         "Set config.FEATURE_COLUMNS explicitly if needed.")
    print(f"[{region}] detected {len(features)} predictor columns.", flush=True)
    required=set(ID_COLS+features); missing=required-set(master.columns)
    if missing: raise ValueError(f"Missing required master columns: {sorted(missing)}")
    master=apply_region_province_order(master, region)
    if master.duplicated(["Province","Year"]).any(): raise ValueError("Duplicate Province-Year rows in master dataset.")
    raw_a=detrend_by_province(master,features)
    raw_a=canonicalize_model_rows(raw_a)
    std_a,scaler_params=standardize_dataset_a(raw_a,features)
    std_a=canonicalize_model_rows(std_a)
    regional=build_regional_dataset(master,features)
    raw_a.to_excel(out_dir/"DatasetA_province_year_nonstandardized.xlsx",index=False)
    std_a.to_excel(out_dir/"DatasetA_province_year_standardized.xlsx",index=False)
    scaler_params.to_excel(out_dir/"DatasetA_scaler_parameters.xlsx",index=False)
    regional.to_excel(out_dir/"DatasetB_regional_weighted_and_yield_classes.xlsx",index=False)
    plot_yield_classes(regional,region,out_dir/"regional_yield_classes_and_PV.png")
    data_dictionary = build_data_dictionary(master, features)
    data_dictionary.to_excel(out_dir / f"{region}_data_dictionary.xlsx", index=False)
    data_dictionary.to_csv(out_dir / f"{region}_data_dictionary.csv", index=False)
    audit=pd.DataFrame({
        "Metric":[
            "Region","Provinces","Province-Year rows","Years","First year","Last year",
            "Low years","Normal years","High years","PV",
            "Yield unit","Harvested area unit",
            "Model row order","RF tuning CV"
        ],
        "Value":[
            region,master.Province.nunique(),len(master),regional.Year.nunique(),regional.Year.min(),regional.Year.max(),
            (regional.Yield_Class=="Low").sum(),(regional.Yield_Class=="Normal").sum(),(regional.Yield_Class=="High").sum(),regional.PV.iloc[0],
            str(getattr(cfg, "YIELD_ANALYSIS_UNIT", "t/ha")),
            "not available / not used" if master["Harvested_Area"].isna().all() else str(getattr(cfg, "HARVESTED_AREA_ANALYSIS_UNIT", "ha")),
            "Canonical Province + Year (input-order invariant)",
            (f"GroupKFold by Year; max splits={int(cfg.INNER_CV)}; "
             "single-unit custom series: cap at floor(n_years/2)"
             if getattr(cfg, "COUNTRY", None) == "Custom" else
             f"GroupKFold by Year; n_splits=min({int(cfg.INNER_CV)}, n_unique_years)")
        ]
    })
    audit.to_excel(out_dir/"data_layer_audit.xlsx",index=False)
    return features,raw_a,std_a,scaler_params,regional


def assemble_aggregate_masters(master_map: Dict[str,Path], work_dir: Path, only=None) -> Dict[str,Path]:
    """Build the aggregate masters (e.g. WhF from NF+CF+SF). If `only` is given, only
    the aggregates named in it are built (used when experiments are run separately)."""
    out=dict(master_map)
    if not bool(getattr(cfg, "BUILD_AGGREGATE_EXPERIMENTS", True)):
        return out
    for whole, parts in (getattr(cfg, "AGGREGATE_EXPERIMENT_GROUPS", {}) or {}).items():
        if only is not None and whole not in only:
            continue
        if not all(p in master_map for p in parts):
            continue
        frames=[]
        for p in parts:
            df, _units, _unit_message = read_master_workbook(master_map[p])
            if not np.isfinite(df["Harvested_Area"]).all() or (df["Harvested_Area"]<=0).any():
                raise ValueError(f"{whole}: observed positive harvested areas required for every component ({p}).")
            frames.append(df)
        combo=pd.concat(frames,ignore_index=True)
        if combo.duplicated(["Province","Year"]).any():
            raise ValueError(f"Duplicate Province-Year rows while assembling {whole} from {parts}.")
        combo["Region"]=whole
        path=ensure_dir(work_dir)/f"{whole}_province_year_master.xlsx"
        with pd.ExcelWriter(path,engine="openpyxl") as writer:
            combo.to_excel(writer,sheet_name="Master_Data",index=False)
            pd.DataFrame({
                "Parameter": ["Yield", "Harvested_Area"],
                "Unit": [str(getattr(cfg, "YIELD_ANALYSIS_UNIT", "t/ha")), str(getattr(cfg, "HARVESTED_AREA_ANALYSIS_UNIT", "ha"))],
            }).to_excel(writer, sheet_name="Units", index=False)
        out[whole]=path
        print(f"Built aggregate master: {whole} <- {parts}")
    return out


# Backward-compatible alias for older scripts.
assemble_whole_country_masters = assemble_aggregate_masters


def discover_masters(master_dir: Path) -> Dict[str,Path]:
    """Discover master workbooks; case code is the text before first underscore.

    Examples: SF_input.xlsx -> SF; CASE01_master.xlsx -> CASE01.
    One workbook per case prefix is allowed to keep discovery deterministic.
    """
    files = [p for p in sorted(master_dir.glob(cfg.MASTER_GLOB)) if not p.name.startswith("~$")]
    out = {}
    for p in files:
        stem = p.stem.strip()
        if "_" not in stem:
            print(f"Skipping {p.name}: expected '<CASE>_description.xlsx'.", flush=True)
            continue
        region = stem.split("_", 1)[0].strip()
        if not region:
            print(f"Skipping {p.name}: empty case prefix before first underscore.", flush=True)
            continue
        if region in out:
            raise ValueError(
                f"Multiple master workbooks share case prefix {region!r}: "
                f"{out[region].name!r} and {p.name!r}. Keep one '<CASE>_*.xlsx' file per case."
            )
        # Ignore unrelated spreadsheets rather than treating them as masters.
        try:
            xl = pd.ExcelFile(p)
            probe = pd.read_excel(p, sheet_name="Master_Data" if "Master_Data" in xl.sheet_names else 0, nrows=3)
        except Exception as exc:
            print(f"Skipping {p.name}: cannot read as Excel master ({exc}).", flush=True)
            continue
        required = {"Year", "Yield"} if getattr(cfg, "COUNTRY", None) == "Custom" else {"Year", "Yield", "Harvested_Area"}
        if not required.issubset(probe.columns):
            print(f"Skipping {p.name}: missing required master columns {sorted(required - set(probe.columns))}.", flush=True)
            continue
        out[region] = p
    return out


def fit_tuned_rf(
    X: pd.DataFrame,
    y: pd.Series,
    n_jobs: Optional[int] = None,
    groups: Optional[pd.Series] = None,
):
    """Tune RF with deterministic year-grouped CV when Year groups are supplied.

    Grouping all provinces from the same year in the same validation fold removes
    the earlier dependence of CV membership on row order and avoids splitting a
    single year's provincial observations across training and validation.
    """
    jobs = cfg.RF_N_JOBS if n_jobs is None else int(n_jobs)
    rf = RandomForestRegressor(
        random_state=cfg.RANDOM_STATE,
        oob_score=True,
        bootstrap=True,
        n_jobs=1,
    )

    if groups is not None:
        groups_arr = np.asarray(groups)
        if len(groups_arr) != len(X):
            raise ValueError("groups must have the same number of rows as X.")
        n_groups = int(pd.Series(groups_arr).nunique())
        cv_n = min(int(cfg.INNER_CV), n_groups)
        # Single-unit custom series have only one observation per year. A
        # one-observation validation fold makes the R² tuning score undefined.
        # Preserve the paper profiles; in custom mode ensure at least two
        # validation observations per fold for these short annual series.
        if getattr(cfg, "COUNTRY", None) == "Custom" and len(X) == n_groups:
            cv_n = min(cv_n, n_groups // 2)
        if cv_n < 2:
            raise ValueError("At least two distinct Year groups are required for grouped CV.")
        cv_obj = GroupKFold(n_splits=cv_n)
    else:
        cv_n = min(int(cfg.INNER_CV), len(X))
        if cv_n < 2:
            raise ValueError("Insufficient observations for GridSearchCV.")
        cv_obj = cv_n
        groups_arr = None

    gs = GridSearchCV(
        rf,
        cfg.RF_PARAM_GRID,
        cv=cv_obj,
        scoring="r2",
        n_jobs=jobs,
        refit=True,
        return_train_score=False,
    )
    if groups_arr is None:
        gs.fit(X, y)
    else:
        gs.fit(X, y, groups=groups_arr)
    return gs.best_estimator_, gs.best_params_, float(gs.best_score_)


def plot_manual_shap_bar(region: str, ranking: pd.DataFrame, selected_features: List[str], metrics: dict, out_dir: Path):
    """Historical Paper-2 SHAP bar style, one canonical PNG only."""
    ensure_dir(out_dir)
    top = ranking[ranking["Feature"].isin(selected_features)].copy()
    top = top.sort_values("SHAP_Rank", ascending=True)
    renamed = [rename_feature_for_plot(f) for f in top["Feature"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(renamed, top["Importance"], color="skyblue", height=0.4)
    ax.set_xlabel("Importance", fontproperties=BOLD_FP, fontsize=24)
    ax.set_ylabel("Top features", fontproperties=BOLD_FP, fontsize=24)
    ax.set_title(region, fontproperties=BOLD_FP, fontsize=24)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontproperties(BOLD_FP)
        t.set_fontsize(18)
    ax.invert_yaxis()
    ax.grid(False)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    if len(top) and float(top["Importance"].max()) > 0:
        ax.set_xlim(0, float(top["Importance"].max()) * 1.3)

    legend_lines = [
        f"OOB R²: {metrics['OOB_R2']:.2f}",
        f"OOB RMSE: {metrics['OOB_RMSE']:.2f}",
    ]
    handles = [plt.Line2D([0], [0], color="none") for _ in legend_lines]
    leg = ax.legend(
        handles, legend_lines, loc="lower right", frameon=True,
        framealpha=0.5, edgecolor="black", facecolor="white",
        handletextpad=0.2, borderpad=0.3, labelspacing=0.2,
        handlelength=0.7, prop={"size": 18, "weight": "bold"},
    )
    leg.set_title("RF metrics", prop={"size": 20, "weight": "bold"})
    for h in getattr(leg, "legend_handles", getattr(leg, "legendHandles", [])):
        try:
            h.set_visible(False)
        except Exception:
            pass
    fig.tight_layout(pad=1.2)
    path = Path(out_dir) / "selected_SHAP_feature_importance.png"
    fig.savefig(path, dpi=cfg.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path



def _enrich_shap_ranking_for_selection(ranking: pd.DataFrame, selected_k: int) -> pd.DataFrame:
    out = ranking.copy().sort_values("SHAP_Rank").reset_index(drop=True)
    out["Selected_in_Final_Set"] = out["SHAP_Rank"].astype(int) <= int(selected_k)
    overlaps = []
    for i, row in out.iterrows():
        if i == len(out) - 1:
            overlaps.append(np.nan)
        else:
            overlaps.append(bool(_shap_ci_overlap(row, out.iloc[i + 1])))
    out["CI_Overlap_With_Next_Rank"] = overlaps
    return out


def plot_shap_selection_diagnostic(
    region: str, ranking: pd.DataFrame, selected_k: int, rationale: str, out_dir: Path
):
    """Simple reviewer-facing SHAP ranking plot.

    SHAP's role is deliberately shown without bootstrap-CI/plateau annotations:
    it ranks features, and the final selected Top-k is highlighted. Detailed
    plateau/equivalence diagnostics remain in the Excel audit tables.
    """
    ensure_dir(Path(out_dir))
    max_show = min(len(ranking), max(int(getattr(cfg, "PRIMARY_FEATURE_K_MAX", 9)), int(selected_k)))
    d = ranking.sort_values("SHAP_Rank").head(max_show).copy()
    d = d.sort_values("SHAP_Rank", ascending=False).reset_index(drop=True)

    y = np.arange(len(d))
    selected_mask = d["SHAP_Rank"].astype(int) <= int(selected_k)
    bar_colors = ["tab:blue" if x else "lightgray" for x in selected_mask]

    fig, ax = plt.subplots(figsize=(7.2, max(4.3, 0.42 * len(d) + 1.5)))
    ax.barh(y, d["Importance"].astype(float), color=bar_colors, height=0.62)
    labels = [f"{int(r.SHAP_Rank)}. {rename_feature_for_plot(r.Feature)}" for _, r in d.iterrows()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|", fontweight="bold")
    ax.set_title(f"{experiment_display_label(region)} | SHAP feature ranking", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="tab:blue", label=f"Selected Top-{int(selected_k)}"),
            Patch(facecolor="lightgray", label="Not selected"),
        ],
        loc="lower right", framealpha=0.75,
    )
    fig.tight_layout()
    path = Path(out_dir) / f"{region}_SHAP_feature_ranking.png"
    fig.savefig(path, dpi=cfg.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path

def _selection_rationale_text(selected: dict) -> str:
    reason = str(selected.get("Selection_Status", ""))
    eq = str(selected.get("Equivalent_k_Set", ""))
    base = selected.get("Base_Equivalent_k", np.nan)
    final = int(selected.get("Selected_k_v18", selected.get("k", 0)))
    if "SHAP_PLATEAU_EXTENDED" in reason:
        return (
            f"Selected k={final}. OOB-equivalent candidate(s): {eq}. "
            f"The initial cutoff k={int(base)} would split a contiguous SHAP bootstrap-CI plateau, "
            f"so the cutoff was extended to k={final}."
        )
    if reason == "PRACTICAL_EQUIVALENCE_SMALLEST_K":
        return (
            f"Selected k={final}. OOB-equivalent candidate(s): {eq}. "
            f"The smaller cutoff was retained because SHAP uncertainty did not justify extending "
            f"the boundary to the next equivalent candidate."
        )
    if "IDEAL_FALLBACK" in reason:
        return (
            f"Selected k={final}. No candidate satisfied both OOB equivalence tolerances; "
            f"the explicit equal-weight RMSE/R² ideal-point fallback was used."
        )
    return f"Selected k={final}. Selection status: {reason}."

def _bootstrap_pdp_all_features(
    seed: int,
    X: pd.DataFrame,
    y: pd.Series,
    grids_std: Dict[str, np.ndarray],
    best_params: dict,
    scalers: Dict[str, Tuple[float, float]],
):
    """Paper-3-style efficient bootstrap.

    ONE RF is fitted for a bootstrap replicate, then PDPs for ALL selected
    features are calculated from that same bootstrap model. This preserves
    N_BOOTSTRAPS=100 while avoiding 100 x k separate RF fits.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), len(X))
    Xb = X.iloc[idx].reset_index(drop=True)
    yb = y.iloc[idx].reset_index(drop=True)

    params = dict(best_params)
    params.pop("random_state", None)
    params.pop("n_jobs", None)
    rf = RandomForestRegressor(
        **params,
        random_state=seed,
        bootstrap=True,
        oob_score=False,
        n_jobs=1,
    )
    rf.fit(Xb, yb)

    ym, ys = scalers["Detrended_Yield"]
    curves = {}
    for feature, grid_std in grids_std.items():
        curve_std = calculate_pdp(rf, Xb, feature, grid_std)
        xm, xs = scalers[feature]
        curves[feature] = {
            "x_raw": np.asarray(grid_std, float) * xs + xm,
            "curve_raw": np.asarray(curve_std, float) * ys + ym,
        }
    return curves


def _predict_one_regional_year(
    test_row: pd.Series,
    rules: Dict[str, Dict[str, float]],
    fixed_features: Optional[List[str]] = None,
):
    """Predict one year; LOYO may keep the full fixed-k denominator."""
    rule_features = [f for f, r in rules.items() if r]
    if not rule_features:
        return None, 0, 0, [], [], False
    if fixed_features is not None and bool(getattr(cfg, "LOYO_FIXED_VOTING_DENOMINATOR", True)):
        vote_features = list(fixed_features)
    else:
        vote_features = rule_features

    hits, hit_features, missing_rule_features = [], [], []
    for f in vote_features:
        if f not in rules or not rules.get(f):
            hits.append(0)
            missing_rule_features.append(f)
            continue
        val = test_row.get(f, np.nan)
        hit = bool(feature_rule_hit(float(val), rules[f])) if pd.notna(val) else False
        hits.append(int(hit))
        if hit:
            hit_features.append(f)
    n = len(vote_features)
    if n == 0:
        return None, 0, 0, [], missing_rule_features, False
    required = int(math.ceil(0.5 * n)) if cfg.VOTING_RULE == "AT_LEAST_HALF" else int(math.floor(0.5*n)+1)
    total = int(sum(hits))
    pred = "Low" if total >= required else "Non-low"
    exact_tie = bool(n % 2 == 0 and total == n // 2)
    return pred, total, required, hit_features, missing_rule_features, exact_tie

def evaluate(region: str, regional: pd.DataFrame, th: pd.DataFrame, rules: Dict[str, Dict[str, float]], out_dir: Path):
    """Full-data diagnostic. Alignment semantics remain unchanged from v17."""
    ensure_dir(out_dir)
    features = [f for f, r in rules.items() if r]
    if not features:
        raise ValueError("No evaluable automatic STa rules were generated.")

    data = regional.copy().sort_values("Year").reset_index(drop=True)
    n = len(features)
    required = int(math.ceil(0.5 * n)) if cfg.VOTING_RULE == "AT_LEAST_HALF" else int(math.floor(0.5*n)+1)
    for f in features:
        data[f"LowRisk_{f}"] = [
            int(feature_rule_hit(row.get(f, np.nan), rules[f])) if pd.notna(row.get(f, np.nan)) else np.nan
            for _, row in data.iterrows()
        ]
    lowrisk_cols = [f"LowRisk_{f}" for f in features]
    data["Total_LowRisk"] = data[lowrisk_cols].fillna(0).sum(axis=1)
    data["Aligned (k/n)"] = data["Total_LowRisk"].astype(int).astype(str) + f"/{n}"
    data["True_Class"] = np.where(data["Yield_Class"].eq("Low"), "Low", "Non-low")
    data["Predicted_Class"] = np.where(data["Total_LowRisk"] >= required, "Low", "Non-low")
    data["Prediction_Correct"] = (data["True_Class"] == data["Predicted_Class"]).astype(int)
    data["Exact_50_50_Tie"] = bool(False)
    if n % 2 == 0:
        data["Exact_50_50_Tie"] = data["Total_LowRisk"].astype(int).eq(n // 2)

    y_true = data["True_Class"].map({"Non-low": 0, "Low": 1}).to_numpy()
    y_pred = data["Predicted_Class"].map({"Non-low": 0, "Low": 1}).to_numpy()
    _, f1w, _ = manual_report.save_confusion_matrix(
        region, y_true, y_pred, out_dir, dpi=cfg.FIGURE_DPI, mode="FULL_DATA"
    )
    manual_report.write_alignment_workbook(
        region=region, regional=regional, features=features, rules=rules, data=data, out_dir=out_dir,
    )
    return data, float(f1w)

def _p3_class_view(regional_train: pd.DataFrame) -> pd.DataFrame:
    """Map Paper-2 Low/Normal/High labels to Paper-3 Sh/No/Bo labels."""
    d = regional_train.copy()
    mapping = {"Low": "Sh", "Normal": "No", "High": "Bo"}
    d["_P3_Class"] = d["Yield_Class"].astype(str).map(mapping)
    if d["_P3_Class"].isna().any():
        bad = sorted(d.loc[d["_P3_Class"].isna(), "Yield_Class"].astype(str).unique().tolist())
        raise ValueError(f"Unexpected Paper-2 Yield_Class values for Paper-3 engine: {bad}")
    return d


def _paper3_pareto_rmse_r2(df: pd.DataFrame) -> np.ndarray:
    """Paper-3 Pareto logic with k deliberately removed: min RMSE, max R2."""
    flags = []
    for i, a in df.iterrows():
        dominated = False
        for j, b in df.iterrows():
            if i == j:
                continue
            at_least_as_good = (
                float(b["OOB_RMSE"]) <= float(a["OOB_RMSE"])
                and float(b["OOB_R2"]) >= float(a["OOB_R2"])
            )
            strictly_better = (
                float(b["OOB_RMSE"]) < float(a["OOB_RMSE"])
                or float(b["OOB_R2"]) > float(a["OOB_R2"])
            )
            if at_least_as_good and strictly_better:
                dominated = True
                break
        flags.append(not dominated)
    return np.asarray(flags, dtype=bool)


def _paper3_select_subset_rmse_r2_only(
    subset_table: pd.DataFrame,
    selection_tier: str,
    ranking: pd.DataFrame,
):
    """v18 OFS: OOB practical equivalence, then preserve a contiguous SHAP plateau.

    Pareto is diagnostic only.  Within the active tier, a candidate is
    practically equivalent when it is within the configured tolerance of both
    the best OOB RMSE and the best OOB R².  The smallest equivalent k is the
    starting cutoff.  It is extended to a larger equivalent candidate only if
    all intervening SHAP ranks have overlapping bootstrap CIs, so the cutoff is
    never placed in the middle of an indistinguishable importance plateau.
    """
    result = subset_table.copy().sort_values("k").reset_index(drop=True)
    valid = result.loc[
        pd.to_numeric(result["OOB_RMSE"], errors="coerce").notna()
        & pd.to_numeric(result["OOB_R2"], errors="coerce").notna()
    ].copy()

    result["Selection_Tier"] = str(selection_tier)
    result["Eligible_For_OFS_Selection"] = True
    result["Pareto"] = False
    result["Practically_Equivalent"] = False
    result["SHAP_Plateau_Extended"] = False
    result["Selected_v18"] = False
    # Backward-compatible display field: selected means selected, not legacy Utopia.
    result["Selected_Utopia"] = False
    result["Selection_Status"] = "NOT_SELECTED"
    result["Equivalent_k_Set"] = ""
    result["Base_Equivalent_k"] = np.nan
    result["Selected_k_v18"] = np.nan
    result["Selection_Rationale"] = ""
    result["Best_RMSE_In_Tier"] = np.nan
    result["Best_R2_In_Tier"] = np.nan
    result["Delta_RMSE_pct"] = np.nan
    result["Delta_R2_from_best"] = np.nan
    result["Fallback_Utopia_Distance"] = np.nan
    # Legacy diagnostic columns retained so old readers do not break.
    for c in [
        "B_RMSE", "B_R2", "C_RMSE", "C_R2",
        "Entropy_Weight_RMSE", "Entropy_Weight_R2",
        "Utopia_Distance", "Utopia_Score",
        "Scaling_RMSE_Min_All", "Scaling_RMSE_Max_All",
        "Scaling_R2_Min_All", "Scaling_R2_Max_All",
    ]:
        result[c] = np.nan
    result["Scaling_Base"] = ""
    result["OFS_Selection_Method"] = str(getattr(
        cfg, "FEATURE_SELECTION_METHOD",
        "V18_PRACTICAL_EQUIVALENCE_PLUS_SHAP_PLATEAU"
    ))

    if valid.empty:
        result["Selection_Status"] = "NO_VALID_OFS_SUBSET"
        return None, result

    valid["Pareto"] = _paper3_pareto_rmse_r2(valid)
    pareto_map = dict(zip(valid["k"].astype(int), valid["Pareto"].astype(bool)))
    result["Pareto"] = result["k"].astype(int).map(pareto_map).fillna(False)

    best_rmse = float(valid["OOB_RMSE"].min())
    best_r2 = float(valid["OOB_R2"].max())
    rmse_tol = float(getattr(cfg, "FEATURE_SELECTION_RMSE_REL_TOL", 0.01))
    r2_tol = float(getattr(cfg, "FEATURE_SELECTION_R2_ABS_TOL", 0.01))

    valid["Delta_RMSE_pct"] = (valid["OOB_RMSE"].astype(float) / best_rmse - 1.0) * 100.0
    valid["Delta_R2_from_best"] = best_r2 - valid["OOB_R2"].astype(float)
    valid["Practically_Equivalent"] = (
        valid["OOB_RMSE"].astype(float) <= best_rmse * (1.0 + rmse_tol) + 1e-12
    ) & (
        valid["OOB_R2"].astype(float) >= best_r2 - r2_tol - 1e-12
    )
    # If the active tier contains any non-negative model, do not call a negative
    # R² model practically equivalent merely because it lies a few thousandths
    # from zero.
    if best_r2 >= 0.0:
        valid["Practically_Equivalent"] &= valid["OOB_R2"].astype(float) >= 0.0

    for _, rr in valid.iterrows():
        m = result["k"].astype(int).eq(int(rr["k"]))
        result.loc[m, "Best_RMSE_In_Tier"] = best_rmse
        result.loc[m, "Best_R2_In_Tier"] = best_r2
        result.loc[m, "Delta_RMSE_pct"] = float(rr["Delta_RMSE_pct"])
        result.loc[m, "Delta_R2_from_best"] = float(rr["Delta_R2_from_best"])
        result.loc[m, "Practically_Equivalent"] = bool(rr["Practically_Equivalent"])

    equivalent = valid.loc[valid["Practically_Equivalent"]].sort_values("k").copy()
    eq_ks_list = sorted(equivalent["k"].astype(int).tolist())
    eq_ks_text = ", ".join(map(str, eq_ks_list))
    selection_reason = "PRACTICAL_EQUIVALENCE_SMALLEST_K"
    base_k_for_audit = np.nan

    if not equivalent.empty:
        candidate_ks = sorted(valid["k"].astype(int).tolist())
        eq_ks = set(equivalent["k"].astype(int).tolist())
        base_k = min(eq_ks)
        base_k_for_audit = int(base_k)
        selected_k = base_k
        # Extend only through candidate cutoffs that are themselves equivalent,
        # and only when every SHAP rank across the boundary belongs to the same
        # CI-overlap plateau.
        for target_k in sorted(k for k in eq_ks if k > base_k):
            between_candidates = [k for k in candidate_ks if base_k <= k <= target_k]
            if not all(k in eq_ks for k in between_candidates):
                break
            if _shap_plateau_spans(ranking, base_k, target_k):
                selected_k = target_k
                selection_reason = "PRACTICAL_EQUIVALENCE_SHAP_PLATEAU_EXTENDED"
            else:
                break
    else:
        # Genuine RMSE/R² trade-off: use an explicit equal-weight ideal-point
        # fallback, not entropy weighting. This path is saved visibly in audit.
        rmse_lo, rmse_hi = float(valid["OOB_RMSE"].min()), float(valid["OOB_RMSE"].max())
        r2_lo, r2_hi = float(valid["OOB_R2"].min()), float(valid["OOB_R2"].max())
        rmse_den = max(rmse_hi - rmse_lo, 1e-12)
        r2_den = max(r2_hi - r2_lo, 1e-12)
        valid["Fallback_Utopia_Distance"] = np.sqrt(
            0.5 * ((valid["OOB_RMSE"] - rmse_lo) / rmse_den) ** 2
            + 0.5 * ((r2_hi - valid["OOB_R2"]) / r2_den) ** 2
        )
        ranked = valid.sort_values(
            ["Fallback_Utopia_Distance", "OOB_RMSE", "OOB_R2", "k"],
            ascending=[True, True, False, True], kind="mergesort"
        )
        selected_k = int(ranked.iloc[0]["k"])
        selection_reason = "NO_COMMON_TOLERANCE_SET_EQUAL_WEIGHT_IDEAL_FALLBACK"
        for _, rr in valid.iterrows():
            m = result["k"].astype(int).eq(int(rr["k"]))
            result.loc[m, "Fallback_Utopia_Distance"] = float(rr["Fallback_Utopia_Distance"])

    result["Selected_v18"] = result["k"].astype(int).eq(int(selected_k))
    result["Selected_Utopia"] = result["Selected_v18"]
    result["SHAP_Plateau_Extended"] = result["Selected_v18"] & (
        result["Selection_Status"].astype(str) == "__never__"
    )
    # Set explicit selected-row status/reason.
    result["Selection_Status"] = np.where(
        result["Selected_v18"], selection_reason,
        np.where(result["Practically_Equivalent"], "PRACTICALLY_EQUIVALENT_NOT_SELECTED", "OUTSIDE_PERFORMANCE_TOLERANCE")
    )
    if "SHAP_PLATEAU_EXTENDED" in selection_reason:
        result.loc[result["Selected_v18"], "SHAP_Plateau_Extended"] = True

    result["Equivalent_k_Set"] = eq_ks_text
    result["Base_Equivalent_k"] = base_k_for_audit
    result["Selected_k_v18"] = int(selected_k)
    selected_tmp = result.loc[result["Selected_v18"]].iloc[0].to_dict()
    rationale = _selection_rationale_text(selected_tmp)
    result["Selection_Rationale"] = rationale
    selected = result.loc[result["Selected_v18"]].iloc[0].to_dict()
    return selected, result

def _all_tested_r2_negative(table: pd.DataFrame) -> bool:
    """True when every finite OOB R² in a tested tier is strictly below zero."""
    vals = pd.to_numeric(table.get("OOB_R2", pd.Series(dtype=float)), errors="coerce")
    vals = vals[np.isfinite(vals)]
    return bool(len(vals) > 0 and (vals < 0.0).all())

def _plot_paper3_rmse_r2_selection(summary: pd.DataFrame, selected_k: int, region: str, path: Path):
    """Simple two-panel OOB feature-set selection figure for reviewers."""
    d = summary.sort_values("k").copy()
    ks = d["k"].astype(int).to_numpy()
    rmse = pd.to_numeric(d["OOB_RMSE"], errors="coerce").to_numpy(float)
    r2 = pd.to_numeric(d["OOB_R2"], errors="coerce").to_numpy(float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 7.2), sharex=True)

    ax1.plot(ks, rmse, marker="o", linewidth=2.0, label="OOB RMSE")
    ax1.set_ylabel("OOB RMSE", fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(ks, r2, marker="o", linewidth=2.0, label="OOB R²")
    ax2.axhline(0.0, linestyle="--", linewidth=1.0)
    ax2.set_ylabel("OOB R²", fontweight="bold")
    ax2.set_xlabel("Number of features (SHAP Top-k)", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    sel = d.loc[d["k"].astype(int).eq(int(selected_k))]
    if not sel.empty:
        rr = sel.iloc[0]
        ax1.scatter([int(selected_k)], [float(rr["OOB_RMSE"])], s=95, color="black", zorder=6, label="Selected k")
        ax2.scatter([int(selected_k)], [float(rr["OOB_R2"])], s=95, color="black", zorder=6, label="Selected k")

    ax1.legend(loc="best", framealpha=0.8)
    ax2.legend(loc="best", framealpha=0.8)
    ax1.set_title(f"{experiment_display_label(region)} | Feature-set selection", fontweight="bold")
    ax2.set_xticks(sorted(set(ks.tolist())))
    for ax in (ax1, ax2):
        ax.tick_params(axis="both", labelsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=cfg.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

def run_paper3_rmse_r2_feature_selection(
    region: str,
    raw_a: pd.DataFrame,
    std_a: pd.DataFrame,
    scaler_params: pd.DataFrame,
    full_shortlist: List[str],
    out_dir: Path,
):
    """Odd-first tiered v18 RF→SHAP→Top-k OOB practical-equivalence OFS.

    Search order requested for Paper 2:
      Tier 1: k = 5, 7, 9
      Tier 2: k = 4, 6, 8, only if ALL tested Tier-1 OOB R² values are < 0
      Tier 3: k = 2, 3, only if ALL tested Tier-2 OOB R² values are < 0

    Within the active tier, OOB RMSE/R² define a practical-equivalence set.
    A smaller cutoff is retained unless the cutoff would split a contiguous
    SHAP uncertainty plateau, in which case it is extended to the larger
    equivalent odd candidate.
    """
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    all_features = sorted([f for f in full_shortlist if f in std_a.columns])
    if len(all_features) < 2:
        raise ValueError("Fewer than 2 post-Spearman features are available.")

    y = std_a["Detrended_Yield"].astype(float)
    print(f"[{region}] v18 OFS: all-feature RF + SHAP ranking/uncertainty...", flush=True)
    rank_model, rank_params, rank_cv = fit_tuned_rf(
        std_a[all_features], y,
        n_jobs=cfg.RF_N_JOBS,
        groups=std_a["Year"],
    )
    ranking = shap_ranking(rank_model, std_a[all_features])
    ranking.to_excel(out_dir / "SHAP_feature_ranking.xlsx", index=False)
    ranked_features = ranking["Feature"].tolist()

    tier_defs = [
        ("TIER1_ODD_5_7_9", list(getattr(cfg, "ODD_PRIMARY_FEATURE_KS", (5, 7, 9)))),
        ("TIER2_EVEN_4_6_8", list(getattr(cfg, "EVEN_FALLBACK_FEATURE_KS", (4, 6, 8)))),
        ("TIER3_FALLBACK_2_3", list(getattr(cfg, "SMALL_FALLBACK_FEATURE_KS", (2, 3)))),
    ]
    rows = []
    cache = {}
    tier_audit = []

    def fit_k(k: int, tier_name: str):
        if int(k) > len(ranked_features):
            return
        feats = ranked_features[:int(k)]
        print(f"[{region}] {tier_name}: fitting SHAP Top-{k}...", flush=True)
        model, params, inner_cv = fit_tuned_rf(
            std_a[feats], y,
            n_jobs=cfg.RF_N_JOBS,
            groups=std_a["Year"],
        )
        met = true_oob_metrics(model, std_a, scaler_params)
        row = {
            "k": int(k),
            "Search_Tier": tier_name,
            "Features": "; ".join(feats),
            "Top_Features_List": repr(feats),
            "OOB_R2": met["OOB_R2"],
            "OOB_RMSE": met["OOB_RMSE"],
            "OOB_MAE": met["OOB_MAE"],
            "OOB_Bias": met["OOB_Bias"],
            "Inner_CV_Best_Score": float(inner_cv),
            "Best_Params": repr(params),
        }
        rows.append(row)
        cache[int(k)] = {
            "features": feats,
            "model": model,
            "params": params,
            "metrics": met,
            "cv": float(inner_cv),
        }

    selected = None
    selected_tier = None
    selection_table = None

    for tier_idx, (tier_name, tier_ks) in enumerate(tier_defs, start=1):
        available_ks = [int(k) for k in tier_ks if int(k) <= len(ranked_features)]
        if not available_ks:
            tier_audit.append({
                "Tier": tier_name,
                "Candidate_k": "; ".join(map(str, tier_ks)),
                "Available_k": "",
                "All_Tested_R2_Negative": np.nan,
                "Decision": "SKIPPED_NO_AVAILABLE_K",
            })
            continue

        for k in available_ks:
            if k not in cache:
                fit_k(k, tier_name)

        tier_df = pd.DataFrame([r for r in rows if r["Search_Tier"] == tier_name])
        all_negative = _all_tested_r2_negative(tier_df)
        tier_audit.append({
            "Tier": tier_name,
            "Candidate_k": "; ".join(map(str, tier_ks)),
            "Available_k": "; ".join(map(str, available_ks)),
            "All_Tested_R2_Negative": bool(all_negative),
            "Decision": (
                "FALL_THROUGH_ALL_R2_NEGATIVE"
                if all_negative and tier_idx < len(tier_defs)
                else "ACTIVE_SELECTION_TIER"
            ),
        })

        # Tier 1 or 2 is accepted as soon as NOT ALL candidates are negative.
        # Tier 3 is the terminal fallback and is selected regardless of sign.
        if (not all_negative) or tier_idx == len(tier_defs):
            selected, selection_table = _paper3_select_subset_rmse_r2_only(
                tier_df,
                selection_tier=tier_name,
                ranking=ranking,
            )
            selected_tier = tier_name
            break

    if selected is None or selection_table is None:
        all_rows = pd.DataFrame(rows).sort_values(["Search_Tier", "k"]) if rows else pd.DataFrame()
        all_rows.to_excel(out_dir / "feature_set_selection.xlsx", index=False)
        raise RuntimeError(
            f"[{region}] tiered RMSE/R² OFS could not select a valid feature set."
        )

    # Optional exhaustive reporting audit, disabled by default. Normally the
    # search ends immediately after selection from the first accepted tier.
    # Extra fits, if explicitly requested, never participate in OFS selection.
    if bool(getattr(cfg, "FIT_ALL_SUBSET_KS_FOR_REPORTING", False)):
        report_ks = [int(k) for k in getattr(cfg, "EXPORT_ALL_SUBSET_KS", tuple(range(2, 10)))]
        for k in report_ks:
            if k <= len(ranked_features) and k not in cache:
                fit_k(k, "REPORTING_ONLY_ALL_K")

    # Build one audit table containing all tested tiers. Only the active tier
    # receives v18 equivalence/SHAP-plateau diagnostics; earlier negative tiers are retained as audit.
    tested = pd.DataFrame(rows).sort_values(["Search_Tier", "k"]).reset_index(drop=True)

    # Retain audit rows for all requested k. Distinguish candidates that were
    # skipped after selection from candidates with insufficient predictors.
    requested_report_ks = [int(k) for k in getattr(cfg, "EXPORT_ALL_SUBSET_KS", tuple(range(2, 10)))]
    present_ks = set(pd.to_numeric(tested.get("k", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
    unavailable_rows = []
    for k in requested_report_ks:
        if k in present_ks:
            continue
        unavailable_rows.append({
            "k": int(k),
            "Search_Tier": (
                "REPORTING_ONLY_UNAVAILABLE" if k > len(ranked_features)
                else "NOT_TESTED_AFTER_OFS_SELECTION"
            ),
            "Features": "",
            "Top_Features_List": "[]",
            "OOB_R2": np.nan,
            "OOB_RMSE": np.nan,
            "OOB_MAE": np.nan,
            "OOB_Bias": np.nan,
            "Inner_CV_Best_Score": np.nan,
            "Best_Params": "",
        })
    if unavailable_rows:
        tested = pd.concat([tested, pd.DataFrame(unavailable_rows)], ignore_index=True, sort=False)
    tested = tested.sort_values("k", kind="mergesort").reset_index(drop=True)
    tested["Active_Selection_Tier"] = tested["Search_Tier"].eq(selected_tier)
    tested["Pareto"] = False
    tested["Selected_Utopia"] = False
    tested["Selection_Status"] = np.select(
        [
            tested["Active_Selection_Tier"],
            tested["Search_Tier"].eq("REPORTING_ONLY_ALL_K"),
            tested["Search_Tier"].eq("REPORTING_ONLY_UNAVAILABLE"),
            tested["Search_Tier"].eq("NOT_TESTED_AFTER_OFS_SELECTION"),
        ],
        [
            "ACTIVE_TIER_NOT_SELECTED",
            "REPORTING_ONLY_NOT_USED_FOR_SELECTION",
            "NOT_AVAILABLE_INSUFFICIENT_POST_SPEARMAN_FEATURES",
            "NOT_TESTED_AFTER_OFS_SELECTION",
        ],
        default="FALLBACK_TRIGGER_TIER",
    )
    for c in [
        "B_RMSE", "B_R2", "C_RMSE", "C_R2",
        "Entropy_Weight_RMSE", "Entropy_Weight_R2",
        "Utopia_Distance", "Utopia_Score",
        "Scaling_RMSE_Min_All", "Scaling_RMSE_Max_All",
        "Scaling_R2_Min_All", "Scaling_R2_Max_All",
        "Best_RMSE_In_Tier", "Best_R2_In_Tier", "Delta_RMSE_pct", "Delta_R2_from_best",
        "Fallback_Utopia_Distance",
    ]:
        tested[c] = np.nan
    for c in ["Practically_Equivalent", "SHAP_Plateau_Extended", "Selected_v18"]:
        tested[c] = False
    tested["Equivalent_k_Set"] = ""
    tested["Base_Equivalent_k"] = np.nan
    tested["Selected_k_v18"] = np.nan
    tested["Selection_Rationale"] = ""
    tested["Scaling_Base"] = ""
    tested["OFS_Selection_Method"] = ""

    for _, rr in selection_table.iterrows():
        mask = (
            tested["Search_Tier"].eq(selected_tier)
            & tested["k"].astype(int).eq(int(rr["k"]))
        )
        for c in selection_table.columns:
            if c in tested.columns and c not in {"Search_Tier", "Features", "Top_Features_List", "Best_Params"}:
                tested.loc[mask, c] = rr[c]
        tested.loc[mask, "Selection_Status"] = rr["Selection_Status"]

    selected_k = int(selected["k"])
    chosen = cache[selected_k]
    fixed_features = list(chosen["features"])
    nonstd = raw_a.copy()
    nonstd["Weighted_Yield"] = nonstd["Yield"].astype(float)
    conversion = pooled_conversion_stats(nonstd, fixed_features)

    ranking_export = _enrich_shap_ranking_for_selection(ranking, selected_k)
    ranking_export.to_excel(out_dir / "SHAP_feature_ranking.xlsx", index=False)

    selected_reason = _selection_rationale_text(selected)
    eq_candidates = str(selected.get("Equivalent_k_Set", ""))
    rationale_df = pd.DataFrame([{
        "Experiment": region,
        "Active_Selection_Tier": selected_tier,
        "Candidate_k_in_Tier": "; ".join(map(str, sorted(selection_table["k"].astype(int).unique()))),
        "Best_OOB_RMSE": float(selection_table["Best_RMSE_In_Tier"].dropna().iloc[0]) if selection_table["Best_RMSE_In_Tier"].notna().any() else np.nan,
        "Best_OOB_R2": float(selection_table["Best_R2_In_Tier"].dropna().iloc[0]) if selection_table["Best_R2_In_Tier"].notna().any() else np.nan,
        "RMSE_relative_tolerance": float(getattr(cfg, "FEATURE_SELECTION_RMSE_REL_TOL", 0.01)),
        "R2_absolute_tolerance": float(getattr(cfg, "FEATURE_SELECTION_R2_ABS_TOL", 0.01)),
        "Practically_equivalent_k": eq_candidates,
        "Initial_smallest_equivalent_k": selected.get("Base_Equivalent_k", np.nan),
        "Final_selected_k": selected_k,
        "SHAP_plateau_extended": bool(selected.get("SHAP_Plateau_Extended", False)),
        "Selection_reason_code": str(selected.get("Selection_Status", "")),
        "Why_selected": selected_reason,
        "Selected_features": "; ".join(fixed_features),
        "SHAP_role": "SHAP ranks features; bootstrap-CI overlap is used only to avoid cutting an OOB-equivalent set through an indistinguishable importance plateau.",
        "Alignment_role": "Alignment is not used to select k; it is used later for STa calibration/evaluation to avoid double-dipping in feature-set selection.",
    }])

    boundary_audit = ranking_export[[
        "SHAP_Rank", "Feature", "Mean_Abs_SHAP", "SHAP_CI_Lower", "SHAP_CI_Upper",
        "CI_Overlap_With_Next_Rank", "Selected_in_Final_Set"
    ]].copy()

    with pd.ExcelWriter(out_dir / "feature_set_selection.xlsx", engine="openpyxl") as writer:
        tested.to_excel(writer, sheet_name="Summary", index=False)
        rationale_df.to_excel(writer, sheet_name="Decision Rationale", index=False)
        pd.DataFrame(tier_audit).to_excel(writer, sheet_name="Tier Audit", index=False)
        ranking_export.to_excel(writer, sheet_name="SHAP Ranking", index=False)
        boundary_audit.to_excel(writer, sheet_name="SHAP Boundary Audit", index=False)
        pd.DataFrame({
            "Rank": range(1, len(fixed_features) + 1),
            "Feature": fixed_features,
        }).to_excel(writer, sheet_name="Selected Features", index=False)

    subset_export = pd.DataFrame({
        "Num_Features": tested["k"].astype(int),
        "Available": tested["k"].astype(int).le(len(ranked_features)),
        "Tested": tested["k"].astype(int).isin(cache),
        "Search_Tier": tested["Search_Tier"],
        "Active_Selection_Tier": tested["Active_Selection_Tier"],
        "OOB R²": tested["OOB_R2"],
        "OOB Bias": tested["OOB_Bias"],
        "OOB RMSE": tested["OOB_RMSE"],
        "OOB MAE": tested["OOB_MAE"],
        "Delta_RMSE_%": tested["Delta_RMSE_pct"],
        "Delta_R2": tested["Delta_R2_from_best"],
        "Practically_Equivalent": tested["Practically_Equivalent"],
        "SHAP_Plateau_Extended": tested["SHAP_Plateau_Extended"],
        "Selected_v18": tested["Selected_v18"],
        "Selection_Status": tested["Selection_Status"],
        "Selection_Rationale": tested["Selection_Rationale"],
        "Best_Params": tested["Best_Params"],
        "Top_Features": tested["Features"],
    }).sort_values("Num_Features", kind="mergesort")
    subset_export.to_excel(out_dir / f"{region}_subset_results.xlsx", index=False)
    tested.sort_values("k", kind="mergesort").to_excel(out_dir / f"{region}_subset_results_audit.xlsx", index=False)

    simple_selection_path = out_dir / f"{region}_feature_set_selection.png"
    _plot_paper3_rmse_r2_selection(
        tested, selected_k, region, simple_selection_path
    )
    # Backward-compatible duplicate name for existing workflows.
    legacy_selection_path = out_dir / "feature_set_selection.png"
    if simple_selection_path != legacy_selection_path:
        try:
            shutil.copyfile(simple_selection_path, legacy_selection_path)
        except Exception:
            pass
    plot_shap_selection_diagnostic(
        region, ranking_export, selected_k, selected_reason, out_dir
    )
    plot_manual_shap_bar(
        region, ranking, fixed_features, chosen["metrics"], out_dir
    )

    _fixed_df_export = pd.DataFrame({
        "Rank": range(1, len(fixed_features) + 1),
        "Feature": fixed_features,
    })
    _fixed_df_export.to_excel(out_dir / "fixed_selected_features.xlsx", index=False)

    pd.DataFrame([{
        "Region": region,
        "Selected_k": selected_k,
        "Selected_Features": "; ".join(fixed_features),
        "Selection_Tier": selected_tier,
        "Selection_Method": str(getattr(cfg, "FEATURE_SELECTION_METHOD", "V18_PRACTICAL_EQUIVALENCE_PLUS_SHAP_PLATEAU")),
        "Tier_Order": "5,7,9 -> if all OOB R²<0 then 4,6,8 -> if all OOB R²<0 then 2,3",
        "k_Used_As_Objective": False,
        "RMSE_Relative_Tolerance": float(getattr(cfg, "FEATURE_SELECTION_RMSE_REL_TOL", 0.01)),
        "R2_Absolute_Tolerance": float(getattr(cfg, "FEATURE_SELECTION_R2_ABS_TOL", 0.01)),
        "SHAP_Plateau_Uses_Bootstrap_CI_Overlap": True,
        "Selected_OOB_R2": chosen["metrics"]["OOB_R2"],
        "Selected_OOB_RMSE": chosen["metrics"]["OOB_RMSE"],
        "Selected_OOB_MAE_reporting_only": chosen["metrics"]["OOB_MAE"],
        "Selected_OOB_Bias_reporting_only": chosen["metrics"]["OOB_Bias"],
        "Delta_RMSE_pct": float(selected.get("Delta_RMSE_pct", np.nan)),
        "Delta_R2_from_best": float(selected.get("Delta_R2_from_best", np.nan)),
        "Practically_Equivalent": bool(selected.get("Practically_Equivalent", False)),
        "SHAP_Plateau_Extended": bool(selected.get("SHAP_Plateau_Extended", False)),
        "Equivalent_k_Set": str(selected.get("Equivalent_k_Set", "")),
        "Initial_Base_k": selected.get("Base_Equivalent_k", np.nan),
        "Selection_Rationale": selected_reason,
        "Fallback_Utopia_Distance": float(selected.get("Fallback_Utopia_Distance", np.nan)),
        "All_Feature_Ranking_RF_Params": repr(rank_params),
        "All_Feature_Ranking_Inner_CV_R2": float(rank_cv),
        "RF_Tuning_CV": "GroupKFold by Year (Paper-2 row-order/leakage safeguard retained)",
    }]).to_excel(out_dir / "selected_model_summary.xlsx", index=False)

    return {
        "selected_k": selected_k,
        "selected_features": fixed_features,
        "model": chosen["model"],
        "params": chosen["params"],
        "metrics": chosen["metrics"],
        "ranking": ranking,
        "conversion": conversion,
        "std_model": std_a,
        "selection_summary": tested,
        "selection_reason": str(selected.get("Selection_Status", getattr(cfg, "FEATURE_SELECTION_METHOD", "V18"))),
        "selection_tier": selected_tier,
    }

def _candidate_pareto_flags_correctness(df: pd.DataFrame) -> np.ndarray:
    """Diagnostic Pareto front: maximize Low/Normal/High correctness."""
    flags = []
    for i, a in df.iterrows():
        dominated = False
        for j, b in df.iterrows():
            if i == j:
                continue
            at_least = (
                float(b["Low_Correct"]) >= float(a["Low_Correct"])
                and float(b["Normal_Correct"]) >= float(a["Normal_Correct"])
                and float(b["High_Correct"]) >= float(a["High_Correct"])
            )
            strict = (
                float(b["Low_Correct"]) > float(a["Low_Correct"])
                or float(b["Normal_Correct"]) > float(a["Normal_Correct"])
                or float(b["High_Correct"]) > float(a["High_Correct"])
            )
            if at_least and strict:
                dominated = True
                break
        flags.append(not dominated)
    return np.asarray(flags, dtype=bool)


def _evaluate_v18_operational_rule(
    training: pd.DataFrame, feature: str, rule: Dict[str, float]
) -> dict:
    """Evaluate the ACTUAL one- or two-sided operational OR rule by class."""
    d = training[["_P3_Class", feature]].dropna().copy()
    values = pd.to_numeric(d[feature], errors="coerce").map(_half_round).to_numpy(float)
    classes = d["_P3_Class"].astype(str).to_numpy()
    hit = np.zeros(len(d), dtype=bool)
    if "lower" in rule:
        hit |= values <= _half_round(float(rule["lower"]))
    if "upper" in rule:
        hit |= values >= _half_round(float(rule["upper"]))

    out = {}
    mapping = [("Sh", "Low"), ("No", "Normal"), ("Bo", "High")]
    for internal, label in mapping:
        m = classes == internal
        n = int(m.sum())
        h = int(hit[m].sum()) if n else 0
        out[f"{label}_N"] = n
        out[f"{label}_Stress_Hits"] = h
        out[f"{label}_Stress_Hit_Rate"] = (h / n) if n else np.nan
        out[f"{label}_Correct"] = (h / n) if label == "Low" and n else ((n - h) / n if n else np.nan)

    vals = [out["Low_Correct"], out["Normal_Correct"], out["High_Correct"]]
    out["Class_Balanced_Alignment"] = float(np.nanmean(vals))
    min_low = int(math.ceil(float(getattr(cfg, "MIN_LOW_SUPPORT_FRACTION", 0.50)) * out["Low_N"]))
    out["Min_Low_Hits_Required"] = min_low
    out["Meets_Min_Low_Support"] = bool(out["Low_Stress_Hits"] >= min_low) if out["Low_N"] else False
    return out


def _direction_candidate_records(
    training_raw: pd.DataFrame, class_col: str, feature: str, direction: str,
    x_raw: np.ndarray, mean_curve: np.ndarray, curves_raw: np.ndarray, pv: float,
    require_outer_tail: bool,
):
    """Return every STa candidate inside every valid same-direction STi interval."""
    selected, candidate_table, sta_details = p3e.derive_best_multi_crossing_threshold(
        training_raw=training_raw, class_col=class_col, feature=feature,
        direction=direction, x_raw=x_raw, mean_curve=mean_curve,
        curves_raw=curves_raw, pv=pv, require_outer_tail=require_outer_tail,
    )
    if sta_details is not None and not sta_details.empty:
        d = sta_details.copy()
        d["Direction"] = str(direction)
        d["Operational_STa"] = d["Candidate"].astype(float).map(_half_round)
        d = d.sort_values(["STi_Candidate_Index", "Operational_STa"], kind="mergesort")
        d = d.drop_duplicates(["STi_Candidate_Index", "Operational_STa"], keep="first")
        return d.reset_index(drop=True), candidate_table

    # Rare fallback if the reference engine produced a selected threshold but no
    # expanded detail table.
    if selected is not None:
        d = pd.DataFrame([{
            "STi_Candidate_Index": int(selected.get("STi_Candidate_Index", 1)),
            "STi_Candidate": float(selected["STi_Candidate"]),
            "STi_Candidate_CI_Lower": float(selected.get("CI_Lower", selected["STi_Candidate"])),
            "STi_Candidate_CI_Upper": float(selected.get("CI_Upper", selected["STi_Candidate"])),
            "STi_Candidate_Bootstrap_Support": float(selected.get("Bootstrap_Support", np.nan)),
            "Candidate": float(selected["Auto_STa_Candidate"]),
            "Operational_STa": _half_round(float(selected["Auto_STa_Candidate"])),
            "Direction": str(direction),
        }])
        return d, candidate_table
    return pd.DataFrame(), candidate_table


def _v18_component_meta(row: pd.Series, prefix: str) -> dict:
    return {
        f"{prefix}_STa": float(row["Operational_STa"]),
        f"{prefix}_STi": float(row["STi_Candidate"]),
        f"{prefix}_CI_Lower": float(row["STi_Candidate_CI_Lower"]),
        f"{prefix}_CI_Upper": float(row["STi_Candidate_CI_Upper"]),
        f"{prefix}_Bootstrap_Support": float(row.get("STi_Candidate_Bootstrap_Support", np.nan)),
        f"{prefix}_STi_Candidate_Index": int(row.get("STi_Candidate_Index", 1)),
    }


def _v18_distance_to_flagged_sh(training: pd.DataFrame, feature: str, r) -> float:
    """Sum over rule sides of |STa - nearest Sh value flagged on that side|.

    A side that flags no Sh year contributes a large constant, so rules whose
    thresholds actually sit next to captured Sh years are preferred."""
    vals = training.loc[training["_P3_Class"].astype(str).eq("Sh"), feature]
    vals = np.asarray([_half_round(v) for v in pd.to_numeric(vals, errors="coerce").dropna()], dtype=float)
    # Target = one buffer (grid step x STA_SH_BUFFER_STEPS) on the non-stress
    # side of the nearest captured Sh year: upper side Sh - step, lower side
    # Sh + step. STa then sits next to the Sh year rather than on it.
    buf = float(getattr(cfg, "STA_SH_BUFFER_STEPS", 1)) * float(p3e._sta_candidate_step(feature))
    total = 0.0
    for side, col in [("lower", "Lower_STa"), ("upper", "Upper_STa")]:
        t = r.get(col, np.nan)
        if t is None or pd.isna(t):
            continue
        t = _half_round(float(t))
        if side == "lower":
            hit = vals[vals <= t]
            total += abs(t - (float(hit.max()) + buf)) if hit.size else 1e6
        else:
            hit = vals[vals >= t]
            total += abs(t - (float(hit.min()) - buf)) if hit.size else 1e6
    return round(total, 10)


def _v18_edge_save(feature: str, training: pd.DataFrame, selected: dict):
    """Move STa just past No/Bo years at the stress end of the margin.

    Applied to each side of the selected rule (STA_EDGE_SAVE, GRID mode only).
    Upper side: if no Sh year lies in [STa, margin end] but No/Bo years do, STa
    is moved to the first grid value above the last of those years. Lower side
    mirrored. The margin end is the grid-rounded bootstrap bound (as plotted), so
    STa can move at most one grid step beyond the margin, and only when no Sh
    year is lost. Example WhF CDD_8: STa 11 -> 12 frees the No. year at 11.5.
    Returns the updated candidate row, or None if nothing changes.
    """
    if not bool(getattr(cfg, "STA_EDGE_SAVE", True)):
        return None
    if str(getattr(cfg, "STA_CANDIDATE_MODE", "GRID")).upper() != "GRID":
        return None
    step = float(p3e._sta_candidate_step(feature))
    tol = 1e-9
    x = pd.to_numeric(training[feature], errors="coerce")
    ok = x.notna()
    vals = np.asarray([_half_round(v) for v in x[ok]], dtype=float)
    cls = training.loc[ok, "_P3_Class"].astype(str).to_numpy()
    sh, non = vals[cls == "Sh"], vals[cls != "Sh"]
    rule, moved = {}, {}
    for side, pre in [("lower", "Lower"), ("upper", "Upper")]:
        a = selected.get(f"{pre}_STa", np.nan)
        if a is None or pd.isna(a):
            continue
        a = float(a)
        rule[side] = a
        if side == "upper":
            end = _half_round(float(selected.get("Upper_CI_Upper", np.nan)))
            if not np.isfinite(end) or end < a:
                continue
            rest_non = non[(non >= a - tol) & (non <= end + tol)]
            if rest_non.size == 0 or np.any((sh >= a - tol) & (sh <= end + tol)):
                continue
            new = math.floor(float(rest_non.max()) / step + tol) * step + step
            if np.any((sh >= a - tol) & (sh < new - tol)):
                continue
        else:
            end = _half_round(float(selected.get("Lower_CI_Lower", np.nan)))
            if not np.isfinite(end) or end > a:
                continue
            rest_non = non[(non <= a + tol) & (non >= end - tol)]
            if rest_non.size == 0 or np.any((sh <= a + tol) & (sh >= end - tol)):
                continue
            new = math.ceil(float(rest_non.min()) / step - tol) * step - step
            if np.any((sh <= a + tol) & (sh > new + tol)):
                continue
        rule[side] = float(round(new, 10))
        moved[side] = (a, rule[side])
    if not moved:
        return None
    out = dict(selected)
    for side, (a, b) in moved.items():
        pre = "Lower" if side == "lower" else "Upper"
        out[f"{pre}_STa"] = b
        out[f"{pre}_Edge_Save_From"] = a
    out.update(_evaluate_v18_operational_rule(training, feature, rule))
    out["Edge_Save"] = True
    return out


def _select_v18_operational_rule(
    feature: str, training: pd.DataFrame, direction_candidates: Dict[str, pd.DataFrame],
    joint_two_sided: bool,
):
    """Select the final operational rule using Low support + class balance.

    For a genuinely two-sided PDP, three operational forms are evaluated:
      1) lower-only,
      2) upper-only, and
      3) lower OR upper.

    This prevents an unsupported tail from being retained merely because the
    mean PDP crosses the pivot on both sides.  The actual rule used later for
    classification is what is scored here.

    Selection hierarchy
    -------------------
    * Prefer candidates meeting the minimum Low-support guardrail.
    * Within that pool, maximize class-balanced alignment.
    * If class-balanced alignment and Low correctness are effectively tied,
      prefer the simpler one-sided rule over BOTH.
    * Remaining ties use smaller STi->STa shift and then bootstrap support.
    * If no candidate meets the Low-support guardrail, first maximize the
      number of Low hits, then apply the same class-balance/simplicity logic.
    """
    rows = []
    lower = direction_candidates.get("lower", pd.DataFrame())
    upper = direction_candidates.get("upper", pd.DataFrame())

    # Always evaluate the one-sided operational forms whenever their candidate
    # thresholds exist.  For interior-only fallback this is also the complete
    # candidate set because an interior pocket is not converted into a BOTH rule.
    for direction, df in [("lower", lower), ("upper", upper)]:
        if df.empty:
            continue
        for _, z in df.iterrows():
            v = float(z["Operational_STa"])
            rule = {direction: v}
            prefix = "Lower" if direction == "lower" else "Upper"
            r = {
                "Feature": feature,
                "Rule_Type": direction.upper(),
                "Rule_Complexity": 1,
                **_v18_component_meta(z, prefix),
            }
            r["Shift_From_STi"] = abs(v - float(z["STi_Candidate"]))
            r["Bootstrap_Support_Tiebreak"] = float(
                z.get("STi_Candidate_Bootstrap_Support", np.nan)
            )
            r.update(_evaluate_v18_operational_rule(training, feature, rule))
            rows.append(r)

    # A genuine two-sided OUTER-tail PDP may retain BOTH sides, but only if the
    # full OR rule outperforms the available one-sided alternatives.
    if joint_two_sided and not lower.empty and not upper.empty:
        for _, l in lower.iterrows():
            for _, u in upper.iterrows():
                lv, uv = float(l["Operational_STa"]), float(u["Operational_STa"])
                if lv >= uv:
                    continue
                rule = {"lower": lv, "upper": uv}
                r = {
                    "Feature": feature,
                    "Rule_Type": "BOTH",
                    "Rule_Complexity": 2,
                    **_v18_component_meta(l, "Lower"),
                    **_v18_component_meta(u, "Upper"),
                }
                r["Shift_From_STi"] = (
                    abs(lv - float(l["STi_Candidate"]))
                    + abs(uv - float(u["STi_Candidate"]))
                )
                r["Bootstrap_Support_Tiebreak"] = float(
                    np.nanmin([r["Lower_Bootstrap_Support"], r["Upper_Bootstrap_Support"]])
                )
                r.update(_evaluate_v18_operational_rule(training, feature, rule))
                rows.append(r)

    audit = pd.DataFrame(rows)
    if audit.empty:
        return None, audit

    audit["Pareto_Diagnostic"] = _candidate_pareto_flags_correctness(audit)

    # Distance from STa to the nearest Sh observation it flags (0.5-grid values),
    # summed over the sides of the rule. Used as tie-break when
    # STA_TIEBREAK_TOWARD_SH is True: among equally good rules, STa is placed as
    # close as possible to the Sh years it captures (e.g. CF CSU_7: 1.5, not 2.5).
    audit["Distance_To_Flagged_Sh"] = [
        _v18_distance_to_flagged_sh(training, feature, r) for _, r in audit.iterrows()
    ]
    toward_sh = bool(getattr(cfg, "STA_TIEBREAK_TOWARD_SH", True))
    tie_col = "Distance_To_Flagged_Sh" if toward_sh else "Shift_From_STi"

    # Stable comparison keys.  Twelve decimals are far below the resolution of
    # the class proportions but avoid floating-point noise defeating the intended
    # "equal performance -> simpler rule" tie-break.
    audit["_Balanced_Key"] = np.round(
        pd.to_numeric(audit["Class_Balanced_Alignment"], errors="coerce"), 12
    )
    audit["_Low_Key"] = np.round(
        pd.to_numeric(audit["Low_Correct"], errors="coerce"), 12
    )

    eligible = audit.loc[audit["Meets_Min_Low_Support"]].copy()
    if not eligible.empty:
        pool = eligible
        status = "MIN_LOW_SUPPORT_PASSED_MAX_CLASS_BALANCED_THEN_SIMPLEST_RULE"
        ranked = pool.sort_values(
            [
                "_Balanced_Key", "_Low_Key", "Rule_Complexity",
                tie_col, "Shift_From_STi", "Bootstrap_Support_Tiebreak", "Rule_Type",
            ],
            ascending=[False, False, True, True, True, False, True],
            kind="mergesort",
        )
    else:
        max_low_hits = int(audit["Low_Stress_Hits"].max())
        pool = audit.loc[audit["Low_Stress_Hits"].astype(int).eq(max_low_hits)].copy()
        status = "LOW_COVERAGE_FALLBACK_MAX_LOW_HITS_THEN_CLASS_BALANCED_SIMPLEST_RULE"
        ranked = pool.sort_values(
            [
                "Low_Stress_Hits", "_Balanced_Key", "_Low_Key",
                "Rule_Complexity", tie_col, "Shift_From_STi",
                "Bootstrap_Support_Tiebreak", "Rule_Type",
            ],
            ascending=[False, False, False, True, True, True, False, True],
            kind="mergesort",
        )

    selected = ranked.iloc[0].to_dict()
    audit["Selected_v18"] = False
    sel_idx = ranked.index[0]
    audit.loc[sel_idx, "Selected_v18"] = True
    audit["Selection_Status"] = "NOT_SELECTED"
    audit.loc[sel_idx, "Selection_Status"] = status
    selected["Selection_Status"] = status

    if str(getattr(cfg, "STA_CANDIDATE_MODE", "GRID")).upper() == "GRID":
        for side, pre in [("lower", "Lower"), ("upper", "Upper")]:
            t = selected.get(f"{pre}_STa", np.nan)
            if t is None or pd.isna(t):
                continue
            lo_, hi_ = p3e._displayed_margin(side, float(selected[f"{pre}_STi"]),
                                             float(selected.get(f"{pre}_CI_Lower", np.nan)),
                                             float(selected.get(f"{pre}_CI_Upper", np.nan)))
            if not (lo_ - 1e-9 <= float(t) <= hi_ + 1e-9):
                raise RuntimeError(f"{feature}: selected {side} STa {t} outside the margin [{lo_}, {hi_}]")

    # Edge save (post-selection, GRID mode): see _v18_edge_save.
    pushed = _v18_edge_save(feature, training, selected)
    if pushed is not None:
        audit.loc[sel_idx, "Selected_v18"] = False
        audit.loc[sel_idx, "Selection_Status"] = status + "|SUPERSEDED_BY_EDGE_SAVE"
        status = status + "|EDGE_SAVE"
        pushed["Selection_Status"] = status
        pushed["Selected_v18"] = True
        audit = pd.concat([audit, pd.DataFrame([pushed])], ignore_index=True, sort=False)
        selected = dict(pushed)

    audit = audit.drop(columns=["_Balanced_Key", "_Low_Key"], errors="ignore")
    selected.pop("_Balanced_Key", None)
    selected.pop("_Low_Key", None)
    return selected, audit


def _derive_rules_in_memory(
    X: pd.DataFrame,
    y: pd.Series,
    regional_train: pd.DataFrame,
    selected_features: List[str],
    model,
    best_params: dict,
    conversion_params: pd.DataFrame,
    n_bootstraps: int,
    bootstrap_n_jobs: int,
    seed_base: int,
):
    """v18.5 PDP/STi engine + operational class-balanced STa selection.

    PDP/PV crossing detection, PV rescue, bootstrap crossings and STi intervals
    remain based on the Paper-3 reference engine.  v18 changes ONLY the final
    operational STa choice: actual lower/upper/both rules are evaluated directly
    by Low/Normal/High correctness, with a >=50% Low-support guardrail where
    feasible and equal class weighting thereafter.
    """
    _sync_paper3_engine_config()
    selected_features = list(selected_features)
    if not selected_features:
        return {}, [], "NO_SELECTED_FEATURES"

    scalers = scaler_dict(conversion_params)
    p3train = _p3_class_view(regional_train)
    if bool(getattr(cfg, "ROUND_FEATURE_VALUES_FOR_STA", True)):
        for _f in selected_features:
            if _f in p3train.columns:
                p3train[_f] = _half_round_series(p3train[_f])
    pv = float(regional_train["PV"].iloc[0])
    low_vals = regional_train.loc[
        regional_train["Yield_Class"].astype(str).eq("Low"), "Detrended_Yield"
    ]
    if low_vals.empty:
        return {}, [], "NO_LOW_TRAINING_YEARS"
    low_mean = float(low_vals.mean())

    grids_std = {
        f: np.linspace(float(X[f].min()), float(X[f].max()), int(cfg.PDP_GRID_RESOLUTION))
        for f in selected_features
    }
    seeds = [int(seed_base) + b for b in range(int(n_bootstraps))]
    boots = Parallel(n_jobs=int(bootstrap_n_jobs))(
        delayed(_bootstrap_pdp_all_features)(seed, X, y, grids_std, best_params, scalers)
        for seed in seeds
    )

    rules = {}
    threshold_rows = []
    operational_candidate_frames = []
    engine_candidate_frames = []
    direction_frames = []
    pdp_records = []
    crossing_records = []

    for feature in selected_features:
        x_raw = np.asarray(
            boots[0][feature]["x_raw"] if boots else grids_std[feature] * scalers[feature][1] + scalers[feature][0],
            dtype=float,
        )
        curves_raw = np.vstack([np.asarray(b[feature]["curve_raw"], dtype=float) for b in boots]) if boots else np.empty((0, len(x_raw)))
        if len(curves_raw) > 0:
            x_raw, curves_raw, _physical_domain_trimmed = _restrict_pdp_to_physical_domain(
                feature, x_raw, curves_raw
            )
        else:
            _physical_domain_trimmed = False
        if len(curves_raw) == 0:
            threshold_rows.append({"Feature": feature, "Direction": "none", "Status": "NO_BOOTSTRAP_CURVES"})
            continue

        mean_curve = np.nanmean(curves_raw, axis=0)
        ci_curve_low = np.nanpercentile(curves_raw, 2.5, axis=0)
        ci_curve_high = np.nanpercentile(curves_raw, 97.5, axis=0)
        pv_info = p3e.resolve_feature_pv_for_crossing(
            x_raw=x_raw, mean_curve=mean_curve, original_pv=pv, sh_yield_mean=low_mean
        )
        effective_pv = float(pv_info["PV_Used"])
        outer_dirs = list(p3e.infer_stress_directions_from_mean_pdp(
            mean_curve=mean_curve, pv=effective_pv, x_raw=x_raw
        ))
        all_crossings = p3e.find_all_crossings(x=x_raw, y=mean_curve, pv=effective_pv)
        flags = p3e._tail_stress_flags(x=x_raw, y=mean_curve, pv=effective_pv)

        for xx, yy, cl, ch in zip(x_raw, mean_curve, ci_curve_low, ci_curve_high):
            pdp_records.append({
                "Feature": feature, "X": float(xx), "PDP_Yield": float(yy),
                "PDP_CI_Lower": float(cl), "PDP_CI_Upper": float(ch),
                "Original_PV": float(pv), "Effective_PV": effective_pv,
                "Physical_Domain_Trimmed": bool(_physical_domain_trimmed),
            })

        require_outer_tail = True
        joint_two_sided = False
        if outer_dirs:
            dirs = [d for d in ["lower", "upper"] if d in set(outer_dirs)]
            if set(dirs) == {"lower", "upper"} and bool(
                getattr(
                    cfg,
                    "ALLOW_TWO_SIDED_OPERATIONAL_RULE",
                    getattr(cfg, "RETAIN_BOTH_VALID_OUTER_TAIL_DIRECTIONS", True),
                )
            ):
                joint_two_sided = True
                direction_source = "PAPER3_OUTER_TAIL_COMPARE_LOWER_UPPER_BOTH_V18_5"
            else:
                # If a two-sided operational rule is intentionally disabled,
                # lower and upper still compete as one-sided candidates.
                direction_source = "PAPER3_OUTER_TAIL_ONE_SIDED_COMPETITION_V18_5"
        else:
            # Interior-only PDP pocket: collect every locally valid crossing
            # direction, but v18 still retains only ONE operational direction.
            dirs = []
            for c in all_crossings:
                d = p3e.classify_mean_pdp_crossing_direction(
                    x=x_raw, y=mean_curve, pv=effective_pv, crossing=float(c)
                )
                if d in {"lower", "upper"} and d not in dirs:
                    dirs.append(d)
            dirs = [d for d in ["lower", "upper"] if d in dirs]
            require_outer_tail = False
            direction_source = "PAPER3_INTERIOR_CROSSING_V18_CLASS_BALANCED"

        if not dirs:
            threshold_rows.append({
                "Feature": feature, "Direction": "none", "Status": "NO_VALID_DIRECTION",
                "Original_PV": float(pv), "Effective_PV": effective_pv,
                "PV_Rescue_Steps": int(pv_info.get("PV_Rescue_N_Steps", 0)),
                "PV_Adjustment_Status": pv_info.get("PV_Adjustment_Status", ""),
                "Direction_Source": "NONE", "Main_Crossings_Total": int(len(all_crossings)),
                "Lower_Tail_Stress": bool(flags["lower"]), "Upper_Tail_Stress": bool(flags["upper"]),
            })
            continue

        direction_candidates = {}
        for direction in dirs:
            details, engine_table = _direction_candidate_records(
                training_raw=p3train, class_col="_P3_Class", feature=feature, direction=direction,
                x_raw=x_raw, mean_curve=mean_curve, curves_raw=curves_raw, pv=effective_pv,
                require_outer_tail=require_outer_tail,
            )
            if not details.empty:
                direction_candidates[direction] = details
            if engine_table is not None and not engine_table.empty:
                z = engine_table.copy()
                z.insert(0, "Feature_For_Audit", feature)
                z["Direction"] = direction
                z["Direction_Source"] = direction_source
                z["Legacy_Selection_Ignored_By_v18"] = True
                engine_candidate_frames.append(z)

        selected_rule, op_audit = _select_v18_operational_rule(
            feature=feature, training=p3train, direction_candidates=direction_candidates,
            joint_two_sided=joint_two_sided,
        )
        if op_audit is not None and not op_audit.empty:
            op_audit = op_audit.copy()
            op_audit["Direction_Source"] = direction_source
            operational_candidate_frames.append(op_audit)

        if selected_rule is None:
            threshold_rows.append({
                "Feature": feature, "Direction": "none", "Status": "NO_V18_OPERATIONAL_CANDIDATE",
                "Original_PV": float(pv), "Effective_PV": effective_pv,
                "PV_Rescue_Steps": int(pv_info.get("PV_Rescue_N_Steps", 0)),
                "PV_Adjustment_Status": pv_info.get("PV_Adjustment_Status", ""),
                "Direction_Source": direction_source,
            })
            continue

        feature_rule = {}
        selected_components = []
        if pd.notna(selected_rule.get("Lower_STa", np.nan)):
            feature_rule["lower"] = float(selected_rule["Lower_STa"])
            selected_components.append(("lower", "Lower"))
        if pd.notna(selected_rule.get("Upper_STa", np.nan)):
            feature_rule["upper"] = float(selected_rule["Upper_STa"])
            selected_components.append(("upper", "Upper"))
        if not feature_rule:
            continue
        rules[feature] = feature_rule

        direction_frames.append(pd.DataFrame([{
            "Feature": feature, "Direction_Source": direction_source,
            "Available_Directions": "; ".join(sorted(direction_candidates)),
            "Selected_Rule_Type": selected_rule.get("Rule_Type", ""),
            "Selected_Directions": "; ".join(feature_rule.keys()),
            "Selection_Status": selected_rule.get("Selection_Status", ""),
            "Low_Correct": selected_rule.get("Low_Correct", np.nan),
            "Normal_Correct": selected_rule.get("Normal_Correct", np.nan),
            "High_Correct": selected_rule.get("High_Correct", np.nan),
            "Class_Balanced_Alignment": selected_rule.get("Class_Balanced_Alignment", np.nan),
        }]))

        for direction, prefix in selected_components:
            sti = float(selected_rule[f"{prefix}_STi"])
            ci_lo = float(selected_rule[f"{prefix}_CI_Lower"])
            ci_hi = float(selected_rule[f"{prefix}_CI_Upper"])
            sta = float(selected_rule[f"{prefix}_STa"])
            if is_nonneg_feature(feature):
                sti = max(0.0, sti)
                ci_lo = max(0.0, ci_lo)
                ci_hi = max(0.0, ci_hi)
                sta = max(0.0, sta)
            for _name, _value in (("sti", sti), ("ci_lo", ci_lo), ("ci_hi", ci_hi), ("sta", sta)):
                if abs(_value) < 1e-12:
                    if _name == "sti": sti = 0.0
                    elif _name == "ci_lo": ci_lo = 0.0
                    elif _name == "ci_hi": ci_hi = 0.0
                    elif _name == "sta": sta = 0.0
            threshold_rows.append({
                "Feature": feature, "Direction": direction, "Status": "OK",
                "Original_PV": float(pv), "Effective_PV": effective_pv,
                "PV_Rescue_Steps": int(pv_info.get("PV_Rescue_N_Steps", 0)),
                "PV_Adjustment_Status": pv_info.get("PV_Adjustment_Status", ""),
                "Direction_Source": direction_source, "Main_Crossings_Total": int(len(all_crossings)),
                "Lower_Tail_Stress": bool(flags["lower"]), "Upper_Tail_Stress": bool(flags["upper"]),
                "STi": sti, "CI_Lower": ci_lo, "CI_Upper": ci_hi,
                "M_Lower": max(0.0, float(sti - ci_lo)), "M_Upper": max(0.0, float(ci_hi - sti)),
                "STa": sta, "STa_Raw_Before_HalfStep": sta,
                "STa_Operational_Rounding": "0.5_GRID",
                "Bootstrap_Valid": np.nan,
                "Bootstrap_Support": selected_rule.get(f"{prefix}_Bootstrap_Support", np.nan),
                "STa_Method": str(getattr(cfg, "STA_SELECTION_METHOD", "V18_CLASS_BALANCED")),
                "STi_Selection_Method": "PDP_CROSSING_CANDIDATE_SELECTED_BY_V18_OPERATIONAL_RULE",
                "Low_Stress_Hit_Rate": selected_rule.get("Low_Stress_Hit_Rate", np.nan),
                "Normal_Stress_Hit_Rate": selected_rule.get("Normal_Stress_Hit_Rate", np.nan),
                "High_Stress_Hit_Rate": selected_rule.get("High_Stress_Hit_Rate", np.nan),
                "Low_Correct": selected_rule.get("Low_Correct", np.nan),
                "Normal_Correct": selected_rule.get("Normal_Correct", np.nan),
                "High_Correct": selected_rule.get("High_Correct", np.nan),
                "Class_Balanced_Alignment": selected_rule.get("Class_Balanced_Alignment", np.nan),
                "Low_Stress_Hits": selected_rule.get("Low_Stress_Hits", np.nan),
                "Low_N": selected_rule.get("Low_N", np.nan),
                "Min_Low_Hits_Required": selected_rule.get("Min_Low_Hits_Required", np.nan),
                "Meets_Min_Low_Support": selected_rule.get("Meets_Min_Low_Support", False),
                "V18_Selection_Status": selected_rule.get("Selection_Status", ""),
                "Edge_Save": pd.notna(selected_rule.get(f"{prefix}_Edge_Save_From", np.nan)),
                "STa_Before_Edge_Save": selected_rule.get(f"{prefix}_Edge_Save_From", np.nan),
                # Backward-compatible hit names.  These are stress-hit rates.
                "Auto_STa_Low_Hit": selected_rule.get("Low_Stress_Hit_Rate", np.nan),
                "Auto_STa_Normal_Hit": selected_rule.get("Normal_Stress_Hit_Rate", np.nan),
                "Auto_STa_High_Hit": selected_rule.get("High_Stress_Hit_Rate", np.nan),
                "Auto_STa_Final_Linear_4_2_3_Score": np.nan,
            })

            # Bootstrap crossing audit aligned to the selected STi.
            for bi, curve_b in enumerate(curves_raw, 1):
                vals = p3e.filter_crossings_by_direction(
                    crossings=p3e.find_all_crossings(x=x_raw, y=curve_b, pv=effective_pv),
                    x=x_raw, y=curve_b, pv=effective_pv, direction=direction,
                    require_outer_tail=require_outer_tail,
                )
                picked = p3e.pick_nearest_crossing(vals, sti)
                crossing_records.append({
                    "Feature": feature, "Direction": direction, "Bootstrap": int(bi), "Crossing": picked,
                })

    _derive_rules_in_memory.last_pdp_df = pd.DataFrame(pdp_records)
    _derive_rules_in_memory.last_candidate_df = (
        pd.concat(operational_candidate_frames, ignore_index=True, sort=False)
        if operational_candidate_frames else pd.DataFrame()
    )
    _derive_rules_in_memory.last_engine_candidate_df = (
        pd.concat(engine_candidate_frames, ignore_index=True, sort=False)
        if engine_candidate_frames else pd.DataFrame()
    )
    _derive_rules_in_memory.last_direction_df = (
        pd.concat(direction_frames, ignore_index=True, sort=False)
        if direction_frames else pd.DataFrame()
    )
    _derive_rules_in_memory.last_crossing_df = pd.DataFrame(crossing_records)
    return rules, threshold_rows, ("OK" if rules else "NO_EVALUABLE_RULES")

def derive_thresholds(
    region: str,
    raw_a: pd.DataFrame,
    std_a: pd.DataFrame,
    regional: pd.DataFrame,
    selected_features: List[str],
    model,
    params,
    scaler_params: pd.DataFrame,
    out_dir: Path,
    ranking: pd.DataFrame = None,
    subset_results: pd.DataFrame = None,
):
    """Full-data thresholds using the exact Paper-3 F1 numerical engine.

    Plotting/reporting remain Paper-2 style.
    """
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    X = std_a[selected_features].astype(float)
    y = std_a["Detrended_Yield"].astype(float)

    # The selected model is already the final full-data candidate model.
    rules, rows, status = _derive_rules_in_memory(
        X=X,
        y=y,
        regional_train=regional,
        selected_features=selected_features,
        model=model,
        best_params=params,
        conversion_params=scaler_params,
        n_bootstraps=int(cfg.N_BOOTSTRAPS),
        bootstrap_n_jobs=int(cfg.BOOTSTRAP_N_JOBS),
        seed_base=int(cfg.RANDOM_STATE) + 9_000_000,
    )
    th = pd.DataFrame(rows)
    th.to_excel(out_dir / "STi_STa_summary.xlsx", index=False)

    pdp_df = getattr(_derive_rules_in_memory, "last_pdp_df", pd.DataFrame())
    cand_df = getattr(_derive_rules_in_memory, "last_candidate_df", pd.DataFrame())
    engine_cand_df = getattr(_derive_rules_in_memory, "last_engine_candidate_df", pd.DataFrame())
    dir_df = getattr(_derive_rules_in_memory, "last_direction_df", pd.DataFrame())
    cross_df = getattr(_derive_rules_in_memory, "last_crossing_df", pd.DataFrame())

    if not cand_df.empty:
        cand_df.to_excel(out_dir / "STi_STa_candidate_audit.xlsx", index=False)
    if not engine_cand_df.empty:
        engine_cand_df.to_excel(out_dir / "legacy_engine_candidate_audit_not_used_for_v18_selection.xlsx", index=False)
    if not dir_df.empty:
        dir_df.to_excel(out_dir / "direction_screen_audit.xlsx", index=False)
    if not pdp_df.empty:
        pdp_df.to_excel(out_dir / "PDP_curve_values.xlsx", index=False)
    if not cross_df.empty:
        cross_df.to_excel(out_dir / "bootstrap_crossings.xlsx", index=False)

    plot_pdp_thresholds(
        region, th, pdp_df,
        out_dir / f"combined_plots_horizontal_{region}.png",
        selected_features, ranking, subset_results,
    )
    manual_report.plot_density_thresholds(
        region, regional, th, rules, out_dir,
        selected_features, dpi=cfg.FIGURE_DPI,
    )
    return th, rules


def process_region(master_path: Path, region: str, results_root: Path):
    """v18 FULL_DATA workflow (discovery, thresholds, full-data evaluation).

    Out-of-sample validation is the separate fully nested LOYO
    (process_region_fully_nested); fixed-signature LOYO has been removed.
    """
    region_out = Path(results_root) / region
    full_diag = region_out / "04_evaluation" / "alignment_results_with_metrics.xlsx"
    run_full_data_eval = True
    completed = full_diag.exists()
    if cfg.SKIP_COMPLETED_REGIONS and completed:
        print(f"[{region}] FULL_DATA outputs already exist -> analysis skipped (no refitting)")
        # Only the cheap plotting step is (re)done from the saved files, so new
        # figures can be added without repeating RF/SHAP/bootstrap/LOYO.
        if bool(getattr(cfg, "PLOT_INDEX_TIMESERIES", True)) and index_ts.saved_results_available(region_out):
            ts_png = region_out / "05_index_timeseries" / f"{region}_selected_index_timeseries.png"
            if ts_png.exists() and not bool(getattr(cfg, "OVERWRITE_EXISTING_FIGURES", False)):
                print(f"[{region}] index time-series figure already exists -> kept", flush=True)
            else:
                try:
                    p = index_ts.plot_from_saved_results(region_out, rule_hit=feature_rule_hit, unit_fn=get_feature_unit)
                    print(f"[{region}] index time-series figure built from saved results: {p}", flush=True)
                except Exception as exc:
                    print(f"[{region}] WARNING index time-series figure failed: {exc!r}", flush=True)
        if bool(getattr(cfg, "PLOT_RF_OBSERVED_VS_PREDICTED", True)) and rf_obs_pred.saved_results_available(region_out):
            op_png = region_out / "06_rf_observed_vs_predicted" / f"{region}_RF_observed_vs_predicted.png"
            if op_png.exists() and not bool(getattr(cfg, "OVERWRITE_EXISTING_FIGURES", False)):
                print(f"[{region}] RF observed-vs-predicted figure already exists -> kept", flush=True)
            else:
                try:
                    res = rf_obs_pred.build_from_saved_results(
                        region_out, overwrite=bool(getattr(cfg, "OVERWRITE_EXISTING_FIGURES", False)),
                        label=experiment_display_label(region), master_path=master_path)
                    if res.get("png") is None:
                        res["png"] = rf_obs_pred.plot_obs_pred(region, res["table"], res["stats"], op_png,
                                                               res["label"], cfg.FIGURE_DPI)
                    print(f"[{region}] RF observed-vs-predicted figure (refit of the saved selected model): {res['png']}", flush=True)
                except Exception as exc:
                    print(f"[{region}] WARNING RF observed-vs-predicted figure failed: {exc!r}", flush=True)
        return

    ensure_dir(region_out)
    print("\n" + "=" * 90)
    print(f"REGION: {region}")
    print(f"MASTER: {master_path}")
    print("MODE  : OOB feature-set selection -> SHAP-ranked Top-k -> class-balanced operational STa")
    print("OFS   : odd-first 5/7/9; negative-R² fallback 4/6/8 then 2/3; SHAP ranks the candidate features")
    print("STa   : >=50% Low support where possible -> max class-balanced correctness")
    print("2-side: compare lower-only, upper-only, and lower-OR-upper; simpler rule wins a true tie")
    print("RUN   : FULL_DATA")
    print("=" * 90)

    master, master_units, unit_message = read_master_workbook(master_path)
    print(f"UNITS : {unit_message}", flush=True)
    d1 = ensure_dir(region_out / "01_data")
    d2 = ensure_dir(region_out / "02_feature_selection")
    d3 = ensure_dir(region_out / "03_thresholds")
    d4 = ensure_dir(region_out / "04_evaluation")

    features, raw_a, std_a, scaler_params, regional = build_data_layers(master, region, d1)
    shortlist, audit, corr, pvals = filter_collinearity(raw_a, features)
    dropped = [f for f in features if f not in shortlist]
    pd.Series(shortlist, name="Shortlisted_Feature").to_frame().to_excel(d2 / "shortlist_after_collinearity.xlsx", index=False)
    pd.Series(dropped, name="Dropped_Feature").to_frame().to_excel(d2 / "dropped_features_after_collinearity.xlsx", index=False)
    audit.to_excel(d2 / "clusters_spearman_audit.xlsx", index=False)
    corr.to_excel(d2 / "abs_spearman_matrix.xlsx")
    pvals.to_excel(d2 / "spearman_pvalues.xlsx")
    plot_corr_heatmap(corr, region, d2 / "abs_spearman_heatmap.png")
    print(f"[{region}] full-data post-collinearity features: {len(shortlist)}")

    selection = run_paper3_rmse_r2_feature_selection(
        region=region, raw_a=raw_a, std_a=std_a, scaler_params=scaler_params,
        full_shortlist=shortlist, out_dir=d2,
    )
    selected_k = int(selection["selected_k"])
    fixed_features = list(selection["selected_features"])
    print(f"[{region}] v18 OFS selected k={selected_k}: {fixed_features}", flush=True)
    print(f"[{region}] selected OOB R²={selection['metrics']['OOB_R2']:.6f} | OOB RMSE={selection['metrics']['OOB_RMSE']:.6f}", flush=True)

    # Reviewer-facing 1:1 plot: observed vs OOB-predicted detrended yield (plotting/export only).
    if bool(getattr(cfg, "PLOT_RF_OBSERVED_VS_PREDICTED", True)):
        try:
            res = rf_obs_pred.export_and_plot(
                region, selection["model"], selection["std_model"], scaler_params, regional,
                ensure_dir(region_out / "06_rf_observed_vs_predicted"),
                label=experiment_display_label(region), dpi=cfg.FIGURE_DPI,
            )
            print(f"[{region}] RF observed-vs-predicted figure: {res['png']}", flush=True)
        except Exception as exc:
            print(f"[{region}] WARNING RF observed-vs-predicted figure failed: {exc!r}", flush=True)

    # Full-data thresholds and full-data (in-sample) evaluation.
    if run_full_data_eval:
        th, rules = derive_thresholds(
            region, raw_a, selection["std_model"], regional, fixed_features,
            selection["model"], selection["params"], selection["conversion"], d3,
            selection["ranking"], selection["selection_summary"],
        )
        print(f"[{region}] final full-data evaluable automatic STa features: {len(rules)}")
        _, full_f1w = evaluate(region, regional, th, rules, d4)
        print(f"[{region}] FULL_DATA diagnostic weighted F1={full_f1w:.3f}", flush=True)

    # Reviewer-facing figure: time series of the selected indicators with STa.
    # Plotting only; thresholds are drawn only when FULL_DATA rules exist.
    _ts_png = region_out / "05_index_timeseries" / f"{region}_selected_index_timeseries.png"
    if bool(getattr(cfg, "PLOT_INDEX_TIMESERIES", True)):
        try:
            ts_path = index_ts.plot_selected_index_timeseries(
                region, regional, raw_a, fixed_features,
                rules if run_full_data_eval else None,
                ensure_dir(region_out / "05_index_timeseries"),
                rule_hit=feature_rule_hit, unit_fn=get_feature_unit,
                display_label=experiment_display_label(region),
                ncols=getattr(cfg, "INDEX_TIMESERIES_NCOLS", None), dpi=cfg.FIGURE_DPI,
            )
            print(f"[{region}] index time-series figure: {ts_path}", flush=True)
        except Exception as exc:  # a plotting problem must never stop the analysis
            print(f"[{region}] WARNING index time-series figure failed: {exc!r}", flush=True)

    print(f"[{region}] v18 FULL_DATA completed", flush=True)

# =============================================================================
# FULLY NESTED year-by-year LOYO (ported from the v18.10 nested package; it calls
# the current shared functions, so feature selection and STa selection are exactly
# those of the FULL_DATA workflow)
# =============================================================================

def _regional_training_view_fully_nested(
    regional_full: pd.DataFrame,
    train_years: List[int],
):
    """Training-only Paper-2 Low/Normal/High classes for one outer LOYO fold.

    The detrended regional yield series is the canonical upstream series produced
    from the master dataset.  Within each outer fold, P10/P90 and PV are
    re-estimated from training years only; the held-out year is not used in these
    quantities.
    """
    years = {int(y) for y in train_years}
    train = (
        regional_full.loc[regional_full["Year"].astype(int).isin(years)]
        .copy()
        .sort_values("Year")
        .reset_index(drop=True)
    )
    if len(train) < 5:
        raise ValueError("Too few regional training years in fully nested LOYO fold.")

    p_low = float(train["Detrended_Yield"].quantile(float(cfg.LOWER_YIELD_QUANTILE)))
    p_high = float(train["Detrended_Yield"].quantile(float(cfg.UPPER_YIELD_QUANTILE)))
    train["Yield_Class"] = "Normal"
    train.loc[train["Detrended_Yield"] <= p_low, "Yield_Class"] = "Low"
    train.loc[train["Detrended_Yield"] >= p_high, "Yield_Class"] = "High"
    normal = train.loc[train["Yield_Class"].eq("Normal"), "Detrended_Yield"]
    if normal.empty:
        raise ValueError("No training-only Normal years were identified in fully nested LOYO fold.")
    pv = float(normal.mean())
    train["P_low"] = p_low
    train["P_high"] = p_high
    train["PV"] = pv
    train["Class_Definition_Source"] = "TRAINING_ONLY_OUTER_FOLD"
    return train, p_low, p_high, pv


def _master_without_heldout_yield(master: pd.DataFrame, heldout_year: int) -> pd.DataFrame:
    """Master copy in which the held-out year cannot influence SSA detrending.

    Per province, the Yield and Harvested_Area of the held-out year are replaced by
    linear interpolation between the neighbouring years (keeps the series continuous,
    as SSA requires). If the held-out year is the first or last year of a province
    series, its rows are dropped instead (the remaining series is still continuous).
    Climate indicators are not touched (the held-out rows are excluded from training
    afterwards anyway).
    """
    heldout_year = int(heldout_year)
    blocks = []
    for prov, g in master.groupby("Province", sort=False):
        g = g.sort_values("Year", kind="stable").copy()
        yrs = g["Year"].astype(int)
        if heldout_year not in set(yrs):
            blocks.append(g)
            continue
        if heldout_year in (int(yrs.min()), int(yrs.max())):
            blocks.append(g.loc[yrs != heldout_year])
            continue
        idx = g.index[yrs == heldout_year]
        for col in ("Yield", "Harvested_Area"):
            if col == "Harvested_Area" and g[col].isna().all():
                continue  # Independent series: no observed area to interpolate.
            g[col] = g[col].astype(float)  # interpolated values are not integers (pandas >= 3 rejects them in int columns)
            v = pd.Series(g[col].values, index=yrs.values)
            v.loc[heldout_year] = np.nan
            v = v.interpolate(method="index")
            g.loc[idx, col] = float(v.loc[heldout_year])
        blocks.append(g)
    return pd.concat(blocks)


def _classify_heldout_from_training_cutoffs(value: float, p_low: float, p_high: float) -> str:
    if float(value) <= float(p_low):
        return "Low"
    if float(value) >= float(p_high):
        return "High"
    return "Normal"


def _nested_fold_paths(region_out: Path, heldout_year: int):
    fold = ensure_dir(Path(region_out) / "02_fully_nested_loyo" / f"heldout_{int(heldout_year)}")
    return {
        "root": fold,
        "spearman": ensure_dir(fold / "01_spearman"),
        "selection": ensure_dir(fold / "02_feature_selection"),
        "thresholds": ensure_dir(fold / "03_thresholds"),
        "diagnostics": ensure_dir(fold / "04_diagnostics"),
        "result": fold / "fold_result.xlsx",
    }


def _run_one_fully_nested_loyo_year(
    fold_id: int,
    heldout_year: int,
    region: str,
    raw_a_full: pd.DataFrame,
    regional_full: pd.DataFrame,
    all_climate_features: List[str],
    region_out: Path,
    master_for_detrend: Optional[pd.DataFrame] = None,
):
    """One outer fold of the fully nested LOYO (training years = all other years).

    master_for_detrend=None: training data come from the canonical SSA detrending of
    the full record (held-out year included in the trend).
    master_for_detrend given (the default in process_region_fully_nested): SSA is refit with
    the held-out year excluded (interpolated), so no information from the held-out
    year enters the training labels, PV or RF target.
    The observed class of the held-out year is the fixed full-data class, and its
    prediction uses only its climate indicators.
    """
    heldout_year = int(heldout_year)
    paths = _nested_fold_paths(region_out, heldout_year)
    detrend_scope = (
        "FULL_RECORD_CANONICAL" if master_for_detrend is None else "HELDOUT_EXCLUDED_INTERPOLATED"
    )

    if bool(getattr(cfg, "SKIP_COMPLETED_FOLDS", True)) and paths["result"].exists():
        try:
            pred_df = pd.read_excel(paths["result"], sheet_name="Prediction")
            # Do not reuse older fully-nested folds whose observed class was
            # redefined from training-only P10/P90.  Fixed full-data truth labels
            # are required for comparable confusion matrices across folds.
            if (
                not pred_df.empty
                and "True_Label_Source" in pred_df.columns
                and str(pred_df.iloc[0]["True_Label_Source"]) == "FIXED_FULL_DATA_CLASS"
                and str(pred_df.iloc[0].get("Detrending_Scope", "FULL_RECORD_CANONICAL")) == detrend_scope
            ):
                pred = pred_df.iloc[0].to_dict()
                sel = pd.read_excel(paths["result"], sheet_name="Selection").iloc[0].to_dict()
                th = pd.read_excel(paths["result"], sheet_name="Thresholds")
                return pred, sel, th.to_dict("records")
        except Exception:
            pass

    years = sorted(regional_full["Year"].astype(int).unique().tolist())
    train_years = [y for y in years if int(y) != heldout_year]
    print(
        f"[{region}] FULLY NESTED fold {fold_id}/{len(years)} | held out {heldout_year} "
        f"| detrending={detrend_scope}: "
        "training-only Spearman -> RF/SHAP -> k -> PDP/STi/STa...",
        flush=True,
    )

    if master_for_detrend is not None:
        # LOYO with the held-out year excluded from SSA: its yield (and area) is
        # interpolated from the neighbouring years (dropped at the series ends), SSA
        # is refit, and the held-out rows are then removed from the training data.
        m_nl = _master_without_heldout_yield(master_for_detrend, heldout_year)
        raw_nl = detrend_by_province(m_nl, all_climate_features)
        raw_train = canonicalize_model_rows(
            raw_nl.loc[raw_nl["Year"].astype(int).isin(train_years)].copy()
        )
        regional_base = build_regional_dataset(m_nl, all_climate_features)
    else:
        raw_train = canonicalize_model_rows(
            raw_a_full.loc[raw_a_full["Year"].astype(int).isin(train_years)].copy()
        )
        regional_base = regional_full
    if raw_train.empty:
        raise RuntimeError(f"Held-out {heldout_year}: empty province-year training data.")

    regional_train, p_low, p_high, pv = _regional_training_view_fully_nested(
        regional_base, train_years
    )
    test_rows = regional_full.loc[regional_full["Year"].astype(int).eq(heldout_year)].copy()
    if len(test_rows) != 1:
        raise RuntimeError(
            f"Held-out {heldout_year}: expected exactly one regional test row, found {len(test_rows)}."
        )
    test_row = test_rows.iloc[0]
    # IMPORTANT: the observed/ground-truth class is fixed ONCE from the full
    # regional record (the same class definition used by the main Paper-2
    # analysis).  Only the training labels/PV used for model fitting remain
    # fold-specific.  This prevents the number/identity of observed Low years
    # from changing merely because each year is held out in turn.
    if "Yield_Class" not in test_rows.columns:
        raise RuntimeError(
            f"Held-out {heldout_year}: full-data Yield_Class is required for fixed-truth fully nested LOYO."
        )
    true3 = str(test_row["Yield_Class"])
    if true3 not in {"Low", "Normal", "High"}:
        raise RuntimeError(
            f"Held-out {heldout_year}: invalid fixed full-data Yield_Class={true3!r}."
        )
    true_bin = "Low" if true3 == "Low" else "Non-low"
    full_p_low = float(regional_full["P_low"].iloc[0]) if "P_low" in regional_full.columns else np.nan
    full_p_high = float(regional_full["P_high"].iloc[0]) if "P_high" in regional_full.columns else np.nan

    # Foldwise yield diagnostic using training years only.
    plot_yield_classes(
        regional_train,
        region,
        paths["diagnostics"] / f"{region}_detrended_yield_classification.png",
    )

    # Foldwise Spearman filtering: held-out year is absent from every provincial row.
    shortlist, audit, corr, pvals = filter_collinearity(raw_train, all_climate_features)
    if len(shortlist) < 2:
        raise RuntimeError(
            f"Held-out {heldout_year}: fewer than two post-Spearman features ({shortlist})."
        )
    pd.Series(shortlist, name="Shortlisted_Feature").to_frame().to_excel(
        paths["spearman"] / "shortlist_after_collinearity.xlsx", index=False
    )
    audit.to_excel(paths["spearman"] / "clusters_spearman_audit.xlsx", index=False)
    corr.to_excel(paths["spearman"] / "abs_spearman_matrix.xlsx")
    pvals.to_excel(paths["spearman"] / "spearman_pvalues.xlsx")
    plot_corr_heatmap(corr, region, paths["spearman"] / "abs_spearman_heatmap.png")

    # Standardization is refit on the training provincial rows only.
    std_train, scaler_params = standardize_dataset_a(raw_train, all_climate_features)
    std_train = canonicalize_model_rows(std_train)

    # Each outer process has its own config module, so temporarily applying the
    # nested inner-worker setting is safe under joblib/loky.
    old_rf_jobs = cfg.RF_N_JOBS
    old_n_boot = cfg.N_BOOTSTRAPS
    old_boot_jobs = cfg.BOOTSTRAP_N_JOBS
    try:
        cfg.RF_N_JOBS = int(getattr(cfg, "FULLY_NESTED_RF_N_JOBS", 1))
        cfg.N_BOOTSTRAPS = int(getattr(cfg, "FULLY_NESTED_N_BOOTSTRAPS", 100))
        cfg.BOOTSTRAP_N_JOBS = int(getattr(cfg, "FULLY_NESTED_BOOTSTRAP_N_JOBS", 1))

        selection = run_paper3_rmse_r2_feature_selection(
            region=region,
            raw_a=raw_train,
            std_a=std_train,
            scaler_params=scaler_params,
            full_shortlist=shortlist,
            out_dir=paths["selection"],
        )
        selected_k = int(selection["selected_k"])
        selected_features = list(selection["selected_features"])

        th, rules = derive_thresholds(
            region=region,
            raw_a=raw_train,
            std_a=selection["std_model"],
            regional=regional_train,
            selected_features=selected_features,
            model=selection["model"],
            params=selection["params"],
            scaler_params=selection["conversion"],
            out_dir=paths["thresholds"],
            ranking=selection["ranking"],
            subset_results=selection["selection_summary"],
        )
    finally:
        cfg.RF_N_JOBS = old_rf_jobs
        cfg.N_BOOTSTRAPS = old_n_boot
        cfg.BOOTSTRAP_N_JOBS = old_boot_jobs

    pred, total_hits, required, hit_features, missing_rule_features, exact_tie = _predict_one_regional_year(
        test_row,
        rules,
        fixed_features=selected_features,
    )
    status = "OK" if pred is not None else "NO_EVALUABLE_RULES"

    pred_row = {
        "Fold": int(fold_id),
        "Year": heldout_year,
        "Status": status,
        "Heldout_Detrended_Yield": float(test_row["Detrended_Yield"]),
        "Training_P10": float(p_low),
        "Training_P90": float(p_high),
        "Training_PV": float(pv),
        "Fixed_FullData_P10": full_p_low,
        "Fixed_FullData_P90": full_p_high,
        "True_Class_3": true3,
        "Fixed_FullData_Yield_Class": true3,
        "True_Class": true_bin,
        "True_Label_Source": "FIXED_FULL_DATA_CLASS",
        "Detrending_Scope": detrend_scope,
        "Training_First_Year": int(train_years[0]),
        "Training_Last_Year": int(train_years[-1]),
        "N_Training_Years": int(len(train_years)),
        "Predicted_Class": pred,
        "Selected_k": selected_k,
        "Selected_Features": "; ".join(selected_features),
        "N_Evaluable_Rules": int(len(rules)),
        "Stress_Hits": int(total_hits),
        "Votes_Required": int(required) if required is not None else np.nan,
        "Aligned (k/n)": f"{int(total_hits)}/{selected_k}",
        "Hit_Features": "; ".join(hit_features),
        "Missing_Rule_Features": "; ".join(missing_rule_features),
        "Exact_50_50_Tie": bool(exact_tie),
        "TFY": bool(exact_tie),
        "OOB_R2": float(selection["metrics"]["OOB_R2"]),
        "OOB_RMSE": float(selection["metrics"]["OOB_RMSE"]),
        "OOB_MAE": float(selection["metrics"]["OOB_MAE"]),
        "OOB_Bias": float(selection["metrics"]["OOB_Bias"]),
        "Selection_Tier": str(selection.get("selection_tier", "")),
        "Selection_Reason": str(selection.get("selection_reason", "")),
    }
    selection_row = {
        "Fold": int(fold_id),
        "Heldout_Year": heldout_year,
        "N_Training_Years": int(len(train_years)),
        "N_Post_Spearman_Features": int(len(shortlist)),
        "Post_Spearman_Features": "; ".join(shortlist),
        "Selected_k": selected_k,
        "Selected_Features": "; ".join(selected_features),
        "OOB_R2": float(selection["metrics"]["OOB_R2"]),
        "OOB_RMSE": float(selection["metrics"]["OOB_RMSE"]),
        "Selection_Tier": str(selection.get("selection_tier", "")),
        "Selection_Reason": str(selection.get("selection_reason", "")),
        "Training_P10": float(p_low),
        "Training_P90": float(p_high),
        "Training_PV": float(pv),
        "Fixed_FullData_P10": full_p_low,
        "Fixed_FullData_P90": full_p_high,
        "Observed_Class_Source": "FIXED_FULL_DATA_CLASS",
    }

    th_export = th.copy()
    if th_export.empty:
        th_export = pd.DataFrame(columns=["Feature", "Direction", "Status"])
    th_export.insert(0, "Heldout_Year", heldout_year)
    th_export.insert(1, "Fold_Selected_k", selected_k)
    th_export.insert(2, "Fold_Selected_Features", "; ".join(selected_features))

    with pd.ExcelWriter(paths["result"], engine="openpyxl") as writer:
        pd.DataFrame([pred_row]).to_excel(writer, sheet_name="Prediction", index=False)
        pd.DataFrame([selection_row]).to_excel(writer, sheet_name="Selection", index=False)
        th_export.to_excel(writer, sheet_name="Thresholds", index=False)

    print(
        f"[{region}] held out {heldout_year}: k={selected_k} | true={true_bin} | "
        f"pred={pred} | hits={total_hits}/{selected_k} | OOB R²={selection['metrics']['OOB_R2']:.3f}",
        flush=True,
    )
    return pred_row, selection_row, th_export.to_dict("records")


def _export_fully_nested_loyo_validation(
    region: str,
    predictions: pd.DataFrame,
    selections: pd.DataFrame,
    threshold_audit: pd.DataFrame,
    out_dir: Path,
):
    out_dir = ensure_dir(Path(out_dir))
    predictions = predictions.sort_values("Year").reset_index(drop=True)
    ok = predictions.loc[
        predictions["Status"].eq("OK") & predictions["Predicted_Class"].notna()
    ].copy()
    if ok.empty:
        raise RuntimeError(f"[{region}] fully nested LOYO produced no valid predictions.")

    yt = ok["True_Class"].map({"Non-low": 0, "Low": 1}).astype(int).to_numpy()
    yp = ok["Predicted_Class"].map({"Non-low": 0, "Low": 1}).astype(int).to_numpy()
    cm = confusion_matrix(yt, yp, labels=[0, 1])

    low_precision = float(precision_score(yt, yp, pos_label=1, zero_division=0))
    low_recall = float(recall_score(yt, yp, pos_label=1, zero_division=0))
    low_f1 = float(f1_score(yt, yp, pos_label=1, zero_division=0))
    nonlow_precision = float(precision_score(yt, yp, pos_label=0, zero_division=0))
    nonlow_recall = float(recall_score(yt, yp, pos_label=0, zero_division=0))
    nonlow_f1 = float(f1_score(yt, yp, pos_label=0, zero_division=0))
    macro_f1 = float((low_f1 + nonlow_f1) / 2.0)
    weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
    acc = float(accuracy_score(yt, yp))

    k_counts = (
        ok["Selected_k"].astype(int).value_counts().sort_index().rename_axis("k").reset_index(name="N_Folds")
    )
    detrend_scopes = (
        sorted(predictions["Detrending_Scope"].dropna().astype(str).unique().tolist())
        if "Detrending_Scope" in predictions.columns else ["FULL_RECORD_CANONICAL"]
    )
    metrics = pd.DataFrame([{
        "Region": region,
        "Validation_Method": "FULLY_NESTED_YEAR_BY_YEAR_LOYO",
        "N_Expected_Years": int(len(predictions)),
        "N_Valid_Predictions": int(len(ok)),
        "Complete_LOYO_Coverage": bool(len(ok) == len(predictions)),
        "Yield_Class_Definition": "FIXED_FULL_DATA_P10_P90_FOR_OBSERVED_TRUTH; TRAINING_ONLY_P10_P90_FOR_FOLD_MODELING",
        "Observed_Truth_Label_Source": "FIXED_FULL_DATA_CLASS",
        "N_Fixed_Low": int((predictions["True_Class_3"].astype(str) == "Low").sum()),
        "N_Fixed_Normal": int((predictions["True_Class_3"].astype(str) == "Normal").sum()),
        "N_Fixed_High": int((predictions["True_Class_3"].astype(str) == "High").sum()),
        "PV_Definition": "TRAINING_ONLY_NORMAL_MEAN_PER_OUTER_FOLD",
        "Spearman_Recomputed_Per_Fold": True,
        "SHAP_Recomputed_Per_Fold": True,
        "k_Selected_Per_Fold": True,
        "RF_Recomputed_Per_Fold": True,
        "PDP_STi_STa_Recomputed_Per_Fold": True,
        "Upstream_SSA_Detrending": (
            "; ".join(detrend_scopes) if detrend_scopes != ["FULL_RECORD_CANONICAL"]
            else "FIXED_CANONICAL_FULL_RECORD_PREPROCESSING"
        ),
        "Feature_Identity_Uses_Full_Record": False,
        "Heldout_Year_Used_In_Selection_Or_Thresholds": False,
        "Voting_Rule": str(cfg.VOTING_RULE),
        "Voting_Denominator": "FOLD_SELECTED_k; missing STa rules count as zero votes",
        "Low_Precision": low_precision,
        "Low_Recall": low_recall,
        "Low_F1": low_f1,
        "NonLow_Precision": nonlow_precision,
        "NonLow_Recall": nonlow_recall,
        "NonLow_F1": nonlow_f1,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Accuracy": acc,
        "TFY_Count": int(ok["Exact_50_50_Tie"].fillna(False).astype(bool).sum()),
        "TFY_Years": "; ".join(
            map(str, ok.loc[ok["Exact_50_50_Tie"].fillna(False).astype(bool), "Year"].astype(int).tolist())
        ),
        "Observed_k_Values": "; ".join(map(str, sorted(ok["Selected_k"].astype(int).unique().tolist()))),
    }])

    xlsx = out_dir / "FULLY_NESTED_LOYO_validation.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="Metrics", index=False)
        predictions.to_excel(writer, sheet_name="Year-by-Year LOYO", index=False)
        selections.sort_values("Heldout_Year").to_excel(writer, sheet_name="Fold Feature Selection", index=False)
        k_counts.to_excel(writer, sheet_name="k Frequency", index=False)
        pd.DataFrame(cm, index=["True Non-low", "True Low"], columns=["Pred Non-low", "Pred Low"]).to_excel(
            writer, sheet_name="Confusion Matrix"
        )
        if threshold_audit is not None and not threshold_audit.empty:
            threshold_audit.sort_values(["Heldout_Year", "Feature"]).to_excel(
                writer, sheet_name="Fold Thresholds", index=False
            )

    png, _f1_plot, _cm_plot = manual_report.save_confusion_matrix(
        region,
        yt,
        yp,
        out_dir,
        dpi=cfg.FIGURE_DPI,
        mode="FULLY_NESTED_LOYO",
        filename=f"{region}_FULLY_NESTED_LOYO_confusion_matrix.png",
    )
    return {"metrics": metrics.iloc[0].to_dict(), "xlsx": xlsx, "png": png}


def run_year_by_year_fully_nested_loyo(
    region: str,
    raw_a: pd.DataFrame,
    regional: pd.DataFrame,
    all_climate_features: List[str],
    region_out: Path,
    out_dir: Path,
    master_for_detrend: Optional[pd.DataFrame] = None,
):
    years = sorted(regional["Year"].astype(int).unique().tolist())
    if len(years) < 3:
        raise ValueError("At least three years are required for fully nested LOYO validation.")

    n_outer = max(1, min(int(getattr(cfg, "FULLY_NESTED_OUTER_N_JOBS", 1)), len(years)))
    print(
        f"[{region}] FULLY NESTED LOYO | {len(years)} held-out years | "
        f"outer workers={n_outer} | RF workers/fold={int(getattr(cfg, 'FULLY_NESTED_RF_N_JOBS', 1))}",
        flush=True,
    )
    tasks = [(i + 1, y) for i, y in enumerate(years)]
    if n_outer == 1:
        results = [
            _run_one_fully_nested_loyo_year(
                i, y, region, raw_a, regional, all_climate_features, region_out,
                master_for_detrend,
            )
            for i, y in tasks
        ]
    else:
        results = Parallel(n_jobs=n_outer, backend="loky")(
            delayed(_run_one_fully_nested_loyo_year)(
                i, y, region, raw_a, regional, all_climate_features, region_out,
                master_for_detrend,
            )
            for i, y in tasks
        )

    predictions = pd.DataFrame([r[0] for r in results]).sort_values("Year").reset_index(drop=True)
    selections = pd.DataFrame([r[1] for r in results]).sort_values("Heldout_Year").reset_index(drop=True)
    threshold_rows = [z for r in results for z in r[2]]
    threshold_audit = pd.DataFrame(threshold_rows)
    return _export_fully_nested_loyo_validation(
        region, predictions, selections, threshold_audit, out_dir
    )


def process_region_fully_nested(master_path: Path, region: str, results_root: Path):
    """Paper-2 fully nested LOYO: per held-out year, Spearman -> RF/SHAP -> k -> PDP/STi/STa
    from training years only, using the SAME current STa rules as FULL_DATA (GRID candidates,
    STa strictly inside the directional margin, tie-break beside the nearest Low year)."""
    region_out = Path(results_root) / region
    final_file = region_out / "03_evaluation" / "FULLY_NESTED_LOYO_validation.xlsx"
    if cfg.SKIP_COMPLETED_REGIONS and final_file.exists():
        # Reuse only results made with held-out-excluded detrending; anything else
        # (e.g. an earlier full-record-detrending run) is recomputed.
        try:
            scope = str(pd.read_excel(final_file, sheet_name="Metrics")["Upstream_SSA_Detrending"].iloc[0])
        except Exception:
            scope = ""
        if "HELDOUT_EXCLUDED_INTERPOLATED" in scope:
            print(f"[{region}] fully nested outputs already exist -> skipped")
            return
        print(f"[{region}] existing fully nested outputs used another detrending ({scope or 'unknown'}) -> recomputed")

    ensure_dir(region_out)
    print("\n" + "=" * 94)
    print(f"REGION: {region}")
    print(f"MASTER: {master_path}")
    print("MODE  : FULLY NESTED year-by-year LOYO")
    print(f"TRUTH : fixed full-data P{100*cfg.LOWER_YIELD_QUANTILE:g}/P{100*cfg.UPPER_YIELD_QUANTILE:g} observed classes for evaluation")
    print(f"FOLD  : SSA without the held-out year + training-only P{100*cfg.LOWER_YIELD_QUANTILE:g}/P{100*cfg.UPPER_YIELD_QUANTILE:g}/PV + Spearman + RF/SHAP + k + PDP/STi/STa")
    print(f"STa   : {p3e._sta_candidate_mode()} candidates inside STi±M; >=50% Low support where feasible -> max class-balanced alignment -> tie-break")
    print("VOTE  : fold-selected k denominator; missing rules do not shrink k")
    print("=" * 94)

    master, _units, unit_message = read_master_workbook(master_path)
    print(f"UNITS : {unit_message}", flush=True)
    d1 = ensure_dir(region_out / "01_data")
    d3 = ensure_dir(region_out / "03_evaluation")

    # Full-record data layers give the fixed observed class and the held-out climate
    # values only. Inside every fold, SSA detrending is refit with the held-out year
    # excluded, followed by training-only classes, PV, feature selection and thresholds.
    features, raw_a, _std_a, _scaler_params, regional = build_data_layers(master, region, d1)
    print("DETR. : SSA refit per fold with the held-out year excluded (interpolated)", flush=True)
    nested = run_year_by_year_fully_nested_loyo(
        region=region,
        raw_a=raw_a,
        regional=regional,
        all_climate_features=features,
        region_out=region_out,
        out_dir=d3,
        master_for_detrend=apply_region_province_order(master, region),
    )
    m = nested["metrics"]
    print(
        f"[{region}] FULLY NESTED LOYO | Low-F1={m['Low_F1']:.3f} | "
        f"Non-low-F1={m['NonLow_F1']:.3f} | Macro-F1={m['Macro_F1']:.3f} | "
        f"Weighted-F1={m['Weighted_F1']:.3f} | TFY={m.get('TFY_Count', 0)}",
        flush=True,
    )
    print(f"[{region}] fully nested completed", flush=True)
