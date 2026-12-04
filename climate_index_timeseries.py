"""Time series of the selected agroclimatic indices (reviewer-facing figure).

Answers the request to "see some example time series of the climate indices".
For each experiment, one panel per selected (SHAP Top-k) indicator shows:

* thin grey lines   : the indicator in each province (Dataset A, raw units),
* bold line         : the harvested-area-weighted regional series (Dataset B),
                      i.e. the series on which STa is evaluated,
* coloured markers  : yield class of each year (Low / Normal / High),
* dashed line(s)    : the operational threshold(s) STa (lower and/or upper),
* light red band    : the stress zone defined by STa (value <= lower STa or
                      value >= upper STa, on the same 0.5 grid as voting),
* ring around point : the year actually signals stress under the STa rule.

The module only plots; it never changes features, thresholds or evaluation.
It can be called inside the pipeline (process_region) or afterwards from saved
results with make_index_timeseries_figure.py.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import matplotlib.patheffects as pe

import config as cfg
from region_order import order_cases

CLASS_COLORS = {"Low": "red", "Normal": "blue", "High": "green"}   # same as yield-class figure
CLASS_LABELS = {"Low": "Low-yield year", "Normal": "Normal-yield year", "High": "High-yield year"}
MONTHS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
          7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
PLOT_VERSION = "2026-11-19b geographic order + title wrap (STa not bold) + mathtext signs"
STRESS_FILL = "#f6d5d5"
# Rendered by matplotlib's own math fonts: independent of the system font
# (≲/≳ as plain characters show as empty boxes with e.g. Arial on Windows).
LE_SYM, GE_SYM = r"$\lesssim$", r"$\gtrsim$"
FS_SUPTITLE, FS_PANEL, FS_TICK, FS_STA, FS_LEGEND, FS_YEAR = 15, 11, 9, 9, 11, 8
PROVINCE_COLOR = "#b8b8b8"
REGIONAL_COLOR = "#222222"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _half_round(x: float) -> float:
    return float(np.round(float(x) * 2.0) / 2.0)


def default_rule_hit(value, rule: Dict[str, float]) -> bool:
    """Same operational logic as stress_threshold_pipeline.feature_rule_hit."""
    if value is None or pd.isna(value) or not rule:
        return False
    rnd = bool(getattr(cfg, "ROUND_FEATURE_VALUES_FOR_STA", True))
    v = _half_round(value) if rnd else float(value)
    hit = False
    if "lower" in rule:
        thr = _half_round(rule["lower"]) if rnd else float(rule["lower"])
        hit = hit or v <= thr
    if "upper" in rule:
        thr = _half_round(rule["upper"]) if rnd else float(rule["upper"])
        hit = hit or v >= thr
    return bool(hit)


def feature_title(feature: str, unit: Optional[str] = None) -> str:
    """'RX5day_5' -> 'RX5day_5 (mm)'. The numeric suffix is the month (5 = May)."""
    return f"{feature} ({unit})" if unit else str(feature)


def month_suffix_note(features: Iterable[str]) -> Optional[str]:
    """Legend note explaining month suffixes actually present, e.g. '_5 = May'."""
    if not bool(getattr(cfg, "FEATURE_MONTH_SUFFIX_LABELS", True)):
        return None
    months = sorted({int(m.group(1)) for f in features
                     for m in [re.match(r"^.*_(\d{1,2})$", str(f))] if m and 1 <= int(m.group(1)) <= 12})
    if not months:
        return None
    return "Indicator suffix = month: " + ", ".join(f"_{k} = {MONTHS[k]}" for k in months)


def sta_label(side: str, value: float) -> str:
    """STₐ: ≲x for lower-side, ≳x for upper-side stress (matplotlib mathtext,
    so the symbols render with any system font)."""
    return f"STₐ: {LE_SYM if side == 'lower' else GE_SYM}{value:g}"


def rules_from_threshold_table(th: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Rebuild operational rules from STi_STa_summary.xlsx (Status == OK rows)."""
    rules: Dict[str, Dict[str, float]] = {}
    if th is None or th.empty:
        return rules
    ok = th[th["Status"].astype(str).eq("OK")]
    for _, r in ok.iterrows():
        d = str(r["Direction"]).lower()
        if d in {"lower", "upper"} and pd.notna(r.get("STa", np.nan)):
            rules.setdefault(str(r["Feature"]), {})[d] = float(r["STa"])
    return rules


def default_unit(feature: str) -> Optional[str]:
    """Same inference as stress_threshold_pipeline.get_feature_unit."""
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


# --------------------------------------------------------------------------- #
# one panel
# --------------------------------------------------------------------------- #
def _draw_panel(ax, feature: str, regional: pd.DataFrame, raw_a: Optional[pd.DataFrame],
                rule: Dict[str, float], rule_hit: Callable, unit: Optional[str],
                show_provinces: bool, title_prefix: str = ""):
    years = regional["Year"].astype(int).to_numpy()
    yreg = pd.to_numeric(regional[feature], errors="coerce").to_numpy(float)

    # provinces (raw units)
    lo_all, hi_all = np.nanmin(yreg), np.nanmax(yreg)
    if show_provinces and raw_a is not None and feature in raw_a.columns and raw_a["Province"].nunique() > 1:
        for _, g in raw_a.groupby("Province", sort=True):
            g = g.sort_values("Year")
            ax.plot(g["Year"], g[feature], color=PROVINCE_COLOR, lw=0.7, alpha=0.9, zorder=1)
            lo_all = min(lo_all, np.nanmin(g[feature]))
            hi_all = max(hi_all, np.nanmax(g[feature]))

    pad = 0.08 * (hi_all - lo_all if hi_all > lo_all else 1.0)
    ymin, ymax = lo_all - pad, hi_all + pad
    if any(k in str(feature).lower() for k in ["cdd", "cwd", "cfd", "ccd", "csu", "rx", "r10", "r20"]):
        ymin = max(ymin, -pad)  # non-negative indicators

    # stress zones from STa
    if "lower" in rule:
        ax.axhspan(ymin, rule["lower"], color=STRESS_FILL, zorder=0, lw=0)
        ax.axhline(rule["lower"], color="black", ls="--", lw=1.1, zorder=2)
    if "upper" in rule:
        ax.axhspan(rule["upper"], ymax, color=STRESS_FILL, zorder=0, lw=0)
        ax.axhline(rule["upper"], color="black", ls="--", lw=1.1, zorder=2)

    # regional series
    ax.plot(years, yreg, color=REGIONAL_COLOR, lw=1.6, zorder=3)
    cls = regional["Yield_Class"].astype(str).to_numpy()
    for c in ["Normal", "High", "Low"]:
        m = cls == c
        ax.scatter(years[m], yreg[m], s=34 if c != "Normal" else 18, color=CLASS_COLORS[c],
                   edgecolor="white", linewidth=0.6, zorder=4)
    if bool(getattr(cfg, "INDEX_TIMESERIES_LABEL_LOW_YEARS", True)):
        for yr, v in zip(years[cls == "Low"], yreg[cls == "Low"]):
            if np.isfinite(v):
                ax.annotate(f"{int(yr) % 100:02d}", (yr, v), xytext=(0, 7), textcoords="offset points",
                            ha="center", va="bottom", fontsize=FS_YEAR, color=CLASS_COLORS["Low"],
                            fontweight="bold", zorder=7,
                            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    if rule:
        hit = np.array([rule_hit(v, rule) for v in yreg], dtype=bool)
        ax.scatter(years[hit], yreg[hit], s=95, facecolor="none", edgecolor="black", linewidth=1.0, zorder=5)

    ax.set_ylim(ymin, ymax)
    ax.set_xlim(years.min() - 0.7, years.max() + 0.7)
    ax.set_title(f"{title_prefix}{feature_title(feature, unit)}", loc="left", fontsize=FS_PANEL, fontweight="bold", pad=3)
    if rule:  # STa shown above the panel (right) so it never hides observations
        txt = "STₐ: " + ", ".join((LE_SYM if k == "lower" else GE_SYM) + f"{rule[k]:g}" for k in ("lower", "upper") if k in rule)
        ax.set_title(txt, loc="right", fontsize=FS_STA + 1, pad=3)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, pad=2)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(5))


def _resolve_title_overlaps(fig, gap_px: float = 6.0):
    """If a panel's STa label (right title) would touch its panel title (left),
    put the STa label on a second line under the panel title instead."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    changed = False
    for ax in fig.axes:
        left, right = ax._left_title, ax._right_title
        if not left.get_text() or not right.get_text():
            continue
        bl, br = left.get_window_extent(r), right.get_window_extent(r)
        if bl.x1 + gap_px > br.x0:
            # Keep the panel title bold on line 1 (an empty line 2 reserves the
            # space) and write the STa label on line 2 in normal weight.
            sta_txt, fs = right.get_text(), right.get_fontsize()
            left.set_text(left.get_text() + "\n ")
            right.set_text("")
            ax.annotate(sta_txt, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3),
                        textcoords="offset points", ha="left", va="bottom",
                        fontsize=fs, fontweight="normal", annotation_clip=False)
            changed = True
    if changed:
        fig.canvas.draw()   # let the layout make room for the two-line titles


def _legend_handles(show_provinces: bool, note: Optional[str] = None) -> list:
    h = []
    if show_provinces:
        h.append(Line2D([], [], color=PROVINCE_COLOR, lw=1.2, label="Province series (Dataset A)"))
    h.append(Line2D([], [], color=REGIONAL_COLOR, lw=1.8, label="Area-weighted regional series (Dataset B)"))
    for c in ["Low", "Normal", "High"]:
        h.append(Line2D([], [], marker="o", ls="", color=CLASS_COLORS[c], markersize=7, label=CLASS_LABELS[c] + (" (label = year, e.g. 18 = 2018)" if c == "Low" and getattr(cfg, "INDEX_TIMESERIES_LABEL_LOW_YEARS", True) else "")))
    h.append(Line2D([], [], color="black", ls="--", lw=1.2,
                    label="STₐ"))
    h.append(Patch(color=STRESS_FILL, label="Stress zone"))
    h.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="black",
                    markersize=10, label="Year signals stress"))
    if note:
        h.append(Line2D([], [], ls="", label=note))
    return h


def _finish_figure(fig, axs_flat, features, show_prov, title, ncol_legend):
    for ax in axs_flat:
        ax.set_xlabel("Year", fontsize=FS_TICK + 1, labelpad=1)
    if title:
        fig.suptitle(title, fontsize=FS_SUPTITLE, fontweight="bold")
    fig.legend(handles=_legend_handles(show_prov), loc="outside lower center",
               ncol=ncol_legend, frameon=False, fontsize=FS_LEGEND, handlelength=1.8,
               columnspacing=1.4, handletextpad=0.5)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def plot_selected_index_timeseries(region: str, regional: pd.DataFrame, raw_a: Optional[pd.DataFrame],
                                   features: Iterable[str], rules: Optional[Dict[str, Dict[str, float]]],
                                   out_dir: Path, rule_hit: Callable = default_rule_hit,
                                   unit_fn: Optional[Callable] = default_unit, display_label: Optional[str] = None,
                                   ncols: Optional[int] = None, dpi: int = 300) -> Path:
    """One figure per experiment: all selected indicators side by side in ONE row
    (ncols=None). An integer ncols wraps the panels onto several rows instead."""
    features = [f for f in features if f in regional.columns]
    if not features:
        return None
    rules = rules or {}
    show_prov = bool(getattr(cfg, "INDEX_TIMESERIES_SHOW_PROVINCES", True))
    ncols = len(features) if not ncols else max(1, min(int(ncols), len(features)))
    nrows = math.ceil(len(features) / ncols)
    w = float(getattr(cfg, "INDEX_TIMESERIES_PANEL_WIDTH", 2.9))
    h = float(getattr(cfg, "INDEX_TIMESERIES_PANEL_HEIGHT", 2.6))
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 1.3), squeeze=False,
                            layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=float(getattr(cfg, "INDEX_TIMESERIES_TITLE_LEGEND_GAP", 0.12)), wspace=0.01, hspace=0.02)
    for i, f in enumerate(features):
        ax = axs[i // ncols][i % ncols]
        _draw_panel(ax, f, regional, raw_a, rules.get(f, {}), rule_hit,
                    unit_fn(f) if unit_fn else None, show_prov, "")
    for j in range(len(features), nrows * ncols):
        axs[j // ncols][j % ncols].set_visible(False)
    _finish_figure(fig, axs[-1], features, show_prov,
                   f"{display_label or region}: time series of the selected agroclimatic indicators",
                   ncol_legend=min(5, max(3, ncols)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{region}_selected_index_timeseries.png"
    _resolve_title_overlaps(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    export_timeseries_table(region, regional, raw_a, features, rules, out_dir, rule_hit)
    return path


def export_timeseries_table(region, regional, raw_a, features, rules, out_dir, rule_hit=default_rule_hit):
    """Tidy table of everything plotted (for checking / supplementary data)."""
    rows = []
    for f in features:
        rule = rules.get(f, {})
        for _, r in regional.iterrows():
            v = r[f]
            rows.append({"Region": region, "Feature": f, "Year": int(r["Year"]), "Level": "Regional (area-weighted)",
                         "Value": v, "Yield_Class": r["Yield_Class"],
                         "STa_Lower": rule.get("lower", np.nan), "STa_Upper": rule.get("upper", np.nan),
                         "Stress_Signal": rule_hit(v, rule) if rule else np.nan})
        if raw_a is not None and f in raw_a.columns:
            for _, r in raw_a.iterrows():
                rows.append({"Region": region, "Feature": f, "Year": int(r["Year"]), "Level": f"Province: {r['Province']}",
                             "Value": r[f]})
    pd.DataFrame(rows).to_excel(Path(out_dir) / f"{region}_selected_index_timeseries_data.xlsx", index=False)


def plot_example_panel_figure(cases: List[dict], out_path: Path, top_n: int = 3,
                              rule_hit: Callable = default_rule_hit, unit_fn: Optional[Callable] = default_unit,
                              dpi: int = 300, title: Optional[str] = None) -> Path:
    """Compact manuscript figure (e.g. NF and NNL), all panels in ONE row.

    cases: list of dicts with keys region, regional, raw_a, features (SHAP order), rules, label.
    For each experiment the top_n SHAP-ranked selected indicators are shown.
    """
    show_prov = bool(getattr(cfg, "INDEX_TIMESERIES_SHOW_PROVINCES", True))
    panels = [(c, f) for c in cases for f in [f for f in c["features"] if f in c["regional"].columns][:top_n]]
    if not panels:
        return None
    w = float(getattr(cfg, "INDEX_TIMESERIES_PANEL_WIDTH", 2.9))
    h = float(getattr(cfg, "INDEX_TIMESERIES_PANEL_HEIGHT", 2.6))
    fig, axs = plt.subplots(1, len(panels), figsize=(w * len(panels), h + 1.3), squeeze=False,
                            layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=float(getattr(cfg, "INDEX_TIMESERIES_TITLE_LEGEND_GAP", 0.12)), wspace=0.01)
    for k, (c, f) in enumerate(panels):
        _draw_panel(axs[0][k], f, c["regional"], c.get("raw_a"), (c.get("rules") or {}).get(f, {}), rule_hit,
                    unit_fn(f) if unit_fn else None, show_prov,
                    f"{c.get('label', c['region'])}: ")
    _finish_figure(fig, axs[0], [f for _, f in panels], show_prov,
                   title or "Time series of selected agroclimatic indicators", ncol_legend=5)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _resolve_title_overlaps(fig)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def plot_all_regions_figure(cases: List[dict], out_path: Path, rule_hit: Callable = default_rule_hit,
                            unit_fn: Optional[Callable] = default_unit, dpi: int = 300,
                            title: Optional[str] = None) -> Optional[Path]:
    """Overall figure: one ROW per experiment, its selected indicators side by side.

    cases: list of dicts with keys region, label, regional, raw_a, features (SHAP order), rules.
    Rows with fewer indicators than the widest row leave the remaining cells empty.
    """
    cases = [c for c in cases if any(f in c["regional"].columns for f in c["features"])]
    if not cases:
        return None
    cases = order_cases(cases)
    show_prov = bool(getattr(cfg, "INDEX_TIMESERIES_SHOW_PROVINCES", True))
    feats = [[f for f in c["features"] if f in c["regional"].columns] for c in cases]
    ncols = max(len(f) for f in feats)
    w = float(getattr(cfg, "INDEX_TIMESERIES_PANEL_WIDTH", 2.9))
    h = float(getattr(cfg, "INDEX_TIMESERIES_PANEL_HEIGHT", 2.6))
    fig = plt.figure(figsize=(w * ncols, h * len(cases) + 1.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=float(getattr(cfg, "INDEX_TIMESERIES_TITLE_LEGEND_GAP", 0.08)),
                                wspace=0.01, hspace=0.03)
    # 2 grid columns per panel so that shorter rows can be centred (offset by one
    # grid column per missing panel).
    gs = fig.add_gridspec(len(cases), 2 * ncols)
    for i, (c, fl) in enumerate(zip(cases, feats)):
        off = ncols - len(fl)
        for j in range(len(fl)):
            ax = fig.add_subplot(gs[i, off + 2 * j: off + 2 * j + 2])
            _draw_panel(ax, fl[j], c["regional"], c.get("raw_a"), (c.get("rules") or {}).get(fl[j], {}), rule_hit,
                        unit_fn(fl[j]) if unit_fn else None, show_prov, f"{c.get('label', c['region'])}: ")
            ax.set_xlabel("Year", fontsize=FS_TICK + 1, labelpad=1)
    if title:
        fig.suptitle(title, fontsize=FS_SUPTITLE, fontweight="bold")
    fig.legend(handles=_legend_handles(show_prov), loc="outside lower center", ncol=5, frameon=False,
               fontsize=FS_LEGEND, handlelength=1.8, columnspacing=1.4, handletextpad=0.5)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _resolve_title_overlaps(fig)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out_path


def build_all_regions_from_saved(results_root: Path, regions: List[str],
                                 out_name: str = "index_timeseries_all.png",
                                 rule_hit: Callable = default_rule_hit, unit_fn: Optional[Callable] = default_unit,
                                 labels: Optional[Dict[str, str]] = None) -> Optional[Path]:
    labels = labels or {}
    cases = []
    for r in regions:
        d = Path(results_root) / r
        if saved_results_available(d):
            c = load_saved_case(d)
            c["label"] = labels.get(r, c["label"])
            cases.append(c)
    return plot_all_regions_figure(cases, Path(results_root) / out_name, rule_hit, unit_fn,
                                   int(getattr(cfg, "FIGURE_DPI", 300)))


# --------------------------------------------------------------------------- #
# build from saved results (no refitting)
# --------------------------------------------------------------------------- #
def load_saved_case(case_dir: Path) -> dict:
    """Read the files already written by run_pipeline.py for one experiment."""
    case_dir = Path(case_dir)
    region = case_dir.name
    d1, d2, d3 = case_dir / "01_data", case_dir / "02_feature_selection", case_dir / "03_thresholds"
    regional = pd.read_excel(d1 / "DatasetB_regional_weighted_and_yield_classes.xlsx")
    raw_path = d1 / "DatasetA_province_year_nonstandardized.xlsx"
    raw_a = pd.read_excel(raw_path) if raw_path.exists() else None
    sel = pd.read_excel(d2 / "feature_set_selection.xlsx", sheet_name="Selected Features").sort_values("Rank")
    th_path = d3 / "STi_STa_summary.xlsx"
    th = pd.read_excel(th_path) if th_path.exists() else pd.DataFrame()   # absent in LOYO-only runs
    label = (getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {}).get(region, region)
    return {"region": region, "regional": regional, "raw_a": raw_a, "label": label,
            "features": sel["Feature"].astype(str).tolist(), "rules": rules_from_threshold_table(th)}


def saved_results_available(case_dir: Path) -> bool:
    case_dir = Path(case_dir)
    return ((case_dir / "01_data" / "DatasetB_regional_weighted_and_yield_classes.xlsx").exists()
            and (case_dir / "02_feature_selection" / "feature_set_selection.xlsx").exists())


def plot_from_saved_results(case_dir: Path, rule_hit: Callable = default_rule_hit,
                            unit_fn: Optional[Callable] = default_unit) -> Optional[Path]:
    c = load_saved_case(case_dir)
    return plot_selected_index_timeseries(
        c["region"], c["regional"], c["raw_a"], c["features"], c["rules"],
        Path(case_dir) / "05_index_timeseries", rule_hit=rule_hit, unit_fn=unit_fn,
        display_label=c["label"], ncols=getattr(cfg, "INDEX_TIMESERIES_NCOLS", None),
        dpi=int(getattr(cfg, "FIGURE_DPI", 300)))
