"""Two reviewer-requested checks of the operational thresholds (Reviewer 3).

A) RF-learned thresholds
   "isn't much of this information already provided through thresholds learned by
   the random forests?" / "...if the thresholds are consistent with the thresholds
   learned by the random forest."
   Every split of the selected RF on each indicator is collected and weighted by
   its impurity decrease (how much that split reduces the squared error). Split
   values are converted to original units with the same pooled conversion as the
   PDP (pooled_conversion_stats), so they are directly comparable with STi, M and
   STa.

B) Skill as a function of the threshold
   "calculate the skill with which each feature can predict low yield years, as a
   function of ... feature threshold. You could then find the thresholds that
   maximised the skill."
   For every threshold on the operational grid (0.5 day / 1 mm) over the whole
   observed range, the one-sided rule is scored with the same function as the STa
   selection (class-balanced alignment, Low support) and with Low-vs-non-Low F1.
   The unconstrained skill maximum is compared with STa (the maximum inside the
   PDP margin).

Nothing in the analysis changes; both checks only read saved results (the RF is
refitted exactly from its saved hyper-parameters, see rf_observed_vs_predicted).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import config as cfg
import climate_index_timeseries as cit
from region_order import order_cases

C_SPLIT = "#2a78d6"
C_SPLIT_LO = "#2a78d6"           # split with lower yield below it  (supports a "<=" rule)
C_SPLIT_UP = "#9cc3ee"           # split with lower yield above it  (supports a ">=" rule)
C_RF = "#0b2f6b"                 # ST_RF: dominant RF split (dark navy, dash-dot)
RF_LABEL = "ST$_{\\mathrm{RF}}$ (dominant RF split, own direction)"
C_BAL, C_F1 = "#222222", "#eb6834"
MARGIN_FILL = "#d9d9d9"
FS_PANEL, FS_TICK, FS_LEG, FS_TITLE = 11, 9, 11, 15


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _rules_rows(th: pd.DataFrame) -> pd.DataFrame:
    if th is None or th.empty:
        return pd.DataFrame()
    return th[th["Status"].astype(str).eq("OK")].copy()


def _margin(p3e, row) -> tuple:
    return p3e._displayed_margin(str(row["Direction"]), float(row["STi"]),
                                 float(row.get("CI_Lower", np.nan)), float(row.get("CI_Upper", np.nan)))


def _sym(direction: str) -> str:
    return cit.LE_SYM if direction == "lower" else cit.GE_SYM


def _panel_frame(ax, title: str):
    ax.set_title(title, loc="left", fontsize=FS_PANEL, fontweight="bold", pad=3)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, pad=2)


def _grid_axes(cases_feats: List[tuple], panel_w=3.0, panel_h=2.5):
    """One row per experiment, panels centred (2 grid columns per panel)."""
    ncols = max(len(f) for _, f in cases_feats)
    fig = plt.figure(figsize=(panel_w * ncols, panel_h * len(cases_feats) + 1.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.08, wspace=0.01, hspace=0.04)
    gs = fig.add_gridspec(len(cases_feats), 2 * ncols)
    axes = []
    for i, (_, feats) in enumerate(cases_feats):
        off = ncols - len(feats)
        axes.append([fig.add_subplot(gs[i, off + 2 * j: off + 2 * j + 2]) for j in range(len(feats))])
    return fig, axes


def _block_axes(cases_feats: List[tuple], ncols: int = 3, panel_w=3.1, panel_h=2.25):
    """Main-text layout: each experiment is a block of rows with ncols panels (left-aligned),
    a new block starts on a new row, and the experiment name stands in a narrow column
    on the left, centred on its block (as in the PDP / density figures)."""
    nrows = [int(np.ceil(len(f) / ncols)) for _, f in cases_feats]
    fig = plt.figure(figsize=(panel_w * ncols + 0.35, panel_h * sum(nrows) + 0.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
    gs = fig.add_gridspec(sum(nrows), ncols + 1, width_ratios=[0.07] + [1] * ncols)
    axes, r0 = [], 0
    for (c, feats), nr in zip(cases_feats, nrows):
        lab = fig.add_subplot(gs[r0:r0 + nr, 0])
        lab.axis("off")
        lab.text(0.5, 0.5, c["label"], rotation=90, ha="center", va="center",
                 fontsize=FS_TITLE + 5, fontweight="bold", transform=lab.transAxes)
        row = []
        for j in range(len(feats)):
            ax = fig.add_subplot(gs[r0 + j // ncols, 1 + j % ncols])
            ax._tc_col = j % ncols
            row.append(ax)
        axes.append(row)
        r0 += nr
    return fig, axes


def _first_column_ylabels(axes):
    """Compact layout: y-axis label only on the first panel of each row."""
    for row in axes:
        for ax in row:
            if getattr(ax, "_tc_col", 0) != 0:
                ax.set_ylabel("")


def _mark_thresholds(ax, rows: pd.DataFrame, p3e, ymax_frac=1.0):
    """STi (dotted), displayed margin (grey) and STa (solid) for each rule side."""
    for _, r in rows.iterrows():
        lo, hi = _margin(p3e, r)
        ax.axvspan(lo, hi, color=MARGIN_FILL, alpha=0.6, lw=0, zorder=0)
        ax.axvline(cit._half_round(float(r["STi"])), color="black", ls=":", lw=1.3, zorder=3)
        ax.axvline(float(r["STa"]), color="black", ls="-", lw=2.2, zorder=4)


def _sta_label(rows: pd.DataFrame, st_rf: Optional[Dict[str, float]] = None) -> str:
    txt = "STₐ: " + ", ".join(f"{_sym(r['Direction'])}{float(r['STa']):g}" for _, r in rows.iterrows())
    if st_rf:
        parts = [f"{_sym(d)}{st_rf[d]:g}" for d in ("lower", "upper") if d in st_rf and st_rf[d] == st_rf[d]]
        if parts:
            txt += "   ST$_{\\mathrm{RF}}$: " + ", ".join(parts)
    return txt


# --------------------------------------------------------------------------- #
# A) RF split thresholds
# --------------------------------------------------------------------------- #
def rf_split_table(rf, features: List[str], conversion: pd.DataFrame) -> pd.DataFrame:
    """All splits of all trees on the selected indicators, in original units."""
    conv = conversion.set_index("Variable")
    names = list(getattr(rf, "feature_names_in_", features))
    rows = []
    for t_i, est in enumerate(rf.estimators_):
        tr = est.tree_
        w, imp = tr.weighted_n_node_samples, tr.impurity
        for n in range(tr.node_count):
            l, r = tr.children_left[n], tr.children_right[n]
            if l == -1:
                continue
            f = names[tr.feature[n]]
            gain = w[n] * imp[n] - w[l] * imp[l] - w[r] * imp[r]
            z = float(tr.threshold[n])
            scale = float(conv.loc[f, "Scale"])
            # which side of the split has the lower (detrended) yield = the stress side.
            # Left child = values <= split. A negative scale flips the axis.
            y_left, y_right = float(tr.value[l].ravel()[0]), float(tr.value[r].ravel()[0])
            low_left = y_left < y_right
            if scale < 0:
                low_left = not low_left
            rows.append({"Tree": t_i, "Feature": f, "Split_std": z,
                         "Split": z * scale + float(conv.loc[f, "Mean"]),
                         "Node_Samples": float(w[n]), "Impurity_Decrease": max(0.0, float(gain)),
                         "Yield_Left": y_left, "Yield_Right": y_right,
                         "Stress_Side": "lower" if low_left else "upper",
                         "Depth_Root": n == 0})
    df = pd.DataFrame(rows)
    tot = df["Impurity_Decrease"].sum()
    df["Weight"] = df["Impurity_Decrease"] / tot if tot > 0 else 1.0 / len(df)
    return df


def _wquantile(x, w, q):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, c, x))


def _grid_mode(x, w, step) -> float:
    if len(x) == 0:
        return np.nan
    grid = np.round(np.asarray(x) / step) * step
    return float(pd.Series(np.asarray(w)).groupby(grid).sum().idxmax())


def rf_split_thresholds(g: pd.DataFrame, rows: pd.DataFrame, step: float) -> Dict[str, float]:
    """ST_RF per rule side: weighted mode (operational grid) of the RF split points.

    Each split has a stress side: the side whose child node predicts the lower
    yield (x <= split -> "lower", x > split -> "upper"). The ST_RF of a "<=" rule is
    the mode of the splits with stress on the lower side, that of a ">=" rule the
    mode of the splits with stress on the upper side, so ST_RF has a direction just
    like STa. Older saved split tables without Stress_Side fall back to the mode of
    all splits (two-sided: split at the midpoint between the two STi)."""
    x, w = g["Split"].to_numpy(float), g["Weight"].to_numpy(float)
    dirs = {str(r["Direction"]): float(r["STi"]) for _, r in rows.iterrows()}
    if "Stress_Side" in g.columns:
        side = g["Stress_Side"].astype(str).to_numpy()
        return {d: _grid_mode(x[side == d], w[side == d], step) for d in dirs}
    if len(dirs) == 2 and "lower" in dirs and "upper" in dirs:
        cut = 0.5 * (dirs["lower"] + dirs["upper"])
        return {"lower": _grid_mode(x[x <= cut], w[x <= cut], step),
                "upper": _grid_mode(x[x > cut], w[x > cut], step)}
    return {d: _grid_mode(x, w, step) for d in dirs}


RF_TWO_SIDED_MIN_SHARE = 30.0     # % of the indicator's split weight the second direction must carry
RF_TWO_SIDED_MIN_BOOT = 50.0      # % of bootstrap RFs in which the second side must reappear
RF_RULE_VERSION = "two-sided-v2"  # stored with saved bootstrap replicates


def _side_at(g, step, t):
    """Split weight per stress side at grid value t."""
    x, w = g["Split"].to_numpy(float), g["Weight"].to_numpy(float)
    at = np.isclose(np.round(x / step) * step, t)
    side = g["Stress_Side"].astype(str).to_numpy()[at]
    return float(w[at][side == "lower"].sum()), float(w[at][side == "upper"].sum())


def rf_own_rule_parts(g: pd.DataFrame, step: float, min_share: float = None) -> dict:
    """ST_RF thresholds and directions from the RF splits only, with the two sides named.

    Primary side (always defined when the splits carry a direction): the weighted mode
    (operational grid) of all split points; its direction is the stress side carrying
    most split weight at that value ("lower" -> "<=" rule, "upper" -> ">=" rule).

    Secondary side (candidate for a two-sided rule), proposed only if all hold:
      * the other direction carries >= min_share % of the indicator's split weight;
      * its own weighted mode (over the splits of that direction) is dominated by that
        direction at that value;
      * the two thresholds bound a no-stress range: at least one grid value lies
        strictly between the "<=" and ">=" thresholds (otherwise the rule flags every year).
    Bootstrap support is NOT checked here; see prune_rf_rule().

    Returns {"primary": (direction, threshold) or None,
             "secondary": (direction, threshold) or None}."""
    out = {"primary": None, "secondary": None}
    if g.empty or "Stress_Side" not in g.columns:
        return out
    min_share = RF_TWO_SIDED_MIN_SHARE if min_share is None else min_share
    x, w = g["Split"].to_numpy(float), g["Weight"].to_numpy(float)
    side = g["Stress_Side"].astype(str).to_numpy()
    t1 = _grid_mode(x, w, step)
    wl, wu = _side_at(g, step, t1)
    d1 = "lower" if wl >= wu else "upper"
    out["primary"] = (d1, t1)
    d2 = "upper" if d1 == "lower" else "lower"
    m2 = side == d2
    if m2.any() and 100 * w[m2].sum() / w.sum() >= min_share:
        t2 = _grid_mode(x[m2], w[m2], step)
        wl2, wu2 = _side_at(g, step, t2)
        local_ok = (wl2 > wu2) if d2 == "lower" else (wu2 > wl2)
        lo_t, hi_t = (t2, t1) if d2 == "lower" else (t1, t2)
        if local_ok and lo_t <= hi_t - 2 * step + 1e-9:     # at least one no-stress grid value between
            out["secondary"] = (d2, t2)
    return out


def rf_own_rule(g: pd.DataFrame, step: float, min_share: float = None) -> Dict[str, float]:
    """ST_RF rule from the split criteria alone (no bootstrap pruning): primary side first,
    then the proposed secondary side if any. Used inside each bootstrap replicate and
    wherever no bootstrap replicates are available."""
    parts = rf_own_rule_parts(g, step, min_share)
    rule = {}
    for key in ("primary", "secondary"):
        if parts[key] is not None:
            rule[parts[key][0]] = parts[key][1]
    return rule


def rf_own_rule_share(g: pd.DataFrame, step: float, direction: str, t: float) -> float:
    """Share (%) of the split weight at grid value t that points in the given direction."""
    wl, wu = _side_at(g, step, t)
    tot = wl + wu
    return 100 * (wl if direction == "lower" else wu) / tot if tot > 0 else np.nan


def boot_direction_stability(boot: Optional[pd.DataFrame], feature: str, direction: str) -> float:
    """% of valid bootstrap RF replicates (those with any ST_RF for the indicator) whose
    rule contains the given stress direction. NaN if no replicates are available."""
    if boot is None or boot.empty:
        return np.nan
    b = boot[boot["Feature"].eq(feature)]
    n = b["Seed"].nunique()
    if n == 0:
        return np.nan
    return 100 * b[b["Direction"].eq(direction)]["Seed"].nunique() / n


def prune_rf_rule(parts: dict, boot: Optional[pd.DataFrame], feature: str,
                  min_boot: float = None) -> dict:
    """Final ST_RF rule after bootstrap checking, treating the two sides differently.

    * Primary side: ALWAYS kept, because it is the dominant impurity-weighted split.
      Its bootstrap directional stability is computed and reported but never used to
      exclude it (also when it is below min_boot).
    * Secondary side: kept only if it was proposed by rf_own_rule_parts() (all split
      criteria) AND it recurs in >= min_boot % of the valid bootstrap replicates.
      Without bootstrap replicates the proposed secondary side is kept (no evidence
      against it), as before.
    A rejected secondary side is never restored; if both sides are below min_boot,
    only the primary side remains.

    Returns {"rule": {direction: threshold} (primary first),
             "primary": (d, t), "secondary": (d, t) or None   # as proposed,
             "primary_stability": %, "secondary_stability": %,
             "secondary_status": "retained" | "removed_low_bootstrap_stability" |
                                 "not_proposed" | "retained_no_bootstrap"}"""
    min_boot = RF_TWO_SIDED_MIN_BOOT if min_boot is None else min_boot
    prim, sec = parts.get("primary"), parts.get("secondary")
    res = {"rule": {}, "primary": prim, "secondary": sec,
           "primary_stability": np.nan, "secondary_stability": np.nan, "secondary_status": "not_proposed"}
    if prim is None:
        return res
    res["rule"][prim[0]] = prim[1]                                   # primary: always kept
    res["primary_stability"] = boot_direction_stability(boot, feature, prim[0])
    if sec is None:
        return res
    stab = boot_direction_stability(boot, feature, sec[0])
    res["secondary_stability"] = stab
    if stab != stab:                                                 # no bootstrap available
        res["rule"][sec[0]] = sec[1]
        res["secondary_status"] = "retained_no_bootstrap"
    elif stab >= min_boot:
        res["rule"][sec[0]] = sec[1]
        res["secondary_status"] = "retained"
    else:
        res["secondary_status"] = "removed_low_bootstrap_stability"
    return res


def final_rf_rule(g: pd.DataFrame, step: float, boot: Optional[pd.DataFrame], feature: str) -> Dict[str, float]:
    """Proposed sides (split criteria) -> bootstrap pruning of the secondary side only."""
    return prune_rf_rule(rf_own_rule_parts(g, step), boot, feature)["rule"]


def _one_bootstrap_st_rf(seed, X, y, params, feats, conv, step_fn):
    """One bootstrap replicate exactly as the PDP margin's (_bootstrap_pdp_all_features):
    same row resampling, same RF settings, same seed -> its own-direction ST_RF per indicator.
    Each replicate records the sides proposed by the split criteria (rf_own_rule); these
    rows give the directional stability used by prune_rf_rule() and the M_RF per side."""
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), len(X))
    Xb, yb = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    prm = dict(params)
    prm.pop("random_state", None)
    prm.pop("n_jobs", None)
    rf = RandomForestRegressor(**prm, random_state=seed, bootstrap=True, oob_score=False, n_jobs=1)
    rf.fit(Xb, yb)
    sp = rf_split_table(rf, feats, conv)
    out = []
    for f in feats:
        g = sp[sp["Feature"].eq(f)]
        rule = rf_own_rule(g, step_fn(f)) if not g.empty else {}
        for d, v in rule.items():
            out.append({"Seed": seed, "Feature": f, "Direction": d, "ST_RF": v,
                        "Rule_Type": "two-sided" if len(rule) == 2 else "one-sided",
                        "Rule_Version": RF_RULE_VERSION})
    return out


def bootstrap_st_rf(X, y, params, feats, conv, step_fn, n_boot, seed_base, n_jobs=-1) -> pd.DataFrame:
    """ST_RF in each of the n_boot bootstrap RFs (the same replicates as the PDP margin)."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(_one_bootstrap_st_rf)(int(seed_base) + b, X, y, params, feats, conv, step_fn)
                                  for b in range(int(n_boot)))
    return pd.DataFrame([r for rr in res for r in rr])


def st_rf_margin(boot: pd.DataFrame, feature: str, direction: str, st_rf: float = np.nan,
                 q=(2.5, 97.5)) -> dict:
    """Directional ST_RF margin (M_RF), built exactly like M for STi.

    The 2.5-97.5 % interval of the bootstrap ST_RF values (same direction only) gives the
    half-width on the stress side; as for M, only that side is kept and both ST_RF and
    the half-width are on the 0.5 operational grid:
        "<=" rule: [ST_RF - hw, ST_RF],  hw = ST_RF - Q2.5
        ">=" rule: [ST_RF, ST_RF + hw],  hw = Q97.5 - ST_RF
    The full two-tailed interval is kept in *_Interval_* for reference."""
    import threshold_engine as _p3e
    b = boot[boot["Feature"].eq(feature)] if not boot.empty else boot
    n = b["Seed"].nunique() if len(b) else 0
    same = b[b["Direction"].eq(direction)]["ST_RF"].to_numpy(float) if n else np.array([])
    out = {"ST_RF_Boot_N": n, "ST_RF_Direction_Stability_%": 100 * len(same) / n if n else np.nan,
           "ST_RF_Margin_Low": np.nan, "ST_RF_Margin_High": np.nan, "ST_RF_Boot_Median": np.nan,
           "ST_RF_Interval_Low": np.nan, "ST_RF_Interval_High": np.nan}
    if len(same) == 0:
        return out
    qlo, qhi = float(np.percentile(same, q[0])), float(np.percentile(same, q[1]))
    c = float(st_rf) if st_rf == st_rf else float(np.median(same))
    c_d = float(_p3e._operational_half_round(c))
    if direction == "lower":
        hw = abs(float(_p3e._operational_half_round(max(0.0, c - qlo))))
        lo, hi = c_d - hw, c_d
    else:
        hw = abs(float(_p3e._operational_half_round(max(0.0, qhi - c))))
        lo, hi = c_d, c_d + hw
    out.update({"ST_RF_Margin_Low": lo, "ST_RF_Margin_High": hi, "ST_RF_Boot_Median": float(np.median(same)),
                "ST_RF_Interval_Low": qlo, "ST_RF_Interval_High": qhi})
    return out


def rf_direction_share(g: pd.DataFrame) -> Dict[str, float]:
    """Share (%) of the split weight with stress on the lower / upper side."""
    if "Stress_Side" not in g.columns or g.empty:
        return {"lower": np.nan, "upper": np.nan}
    w = g["Weight"].to_numpy(float)
    side = g["Stress_Side"].astype(str).to_numpy()
    return {d: 100 * float(w[side == d].sum() / w.sum()) for d in ("lower", "upper")}


def rf_split_summary(splits: pd.DataFrame, th: pd.DataFrame, p3e, unit_step,
                     boot: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per indicator: where the RF splits concentrate vs STi / margin / STa."""
    out = []
    rules = _rules_rows(th)
    for f, g in splits.groupby("Feature", sort=False):
        x, w = g["Split"].to_numpy(), g["Weight"].to_numpy()
        step = unit_step(f)
        # weighted mode on the operational grid
        grid = np.round(x / step) * step
        mode = pd.Series(w).groupby(grid).sum().idxmax()
        rec = {"Feature": f, "N_Splits": len(g), "Split_Weight_Share": float(w.sum()),
               "Weighted_Median": _wquantile(x, w, 0.5), "Weighted_Q25": _wquantile(x, w, 0.25),
               "Weighted_Q75": _wquantile(x, w, 0.75), "Weighted_Mode_Grid": float(mode)}
        rr = rules[rules["Feature"].astype(str).eq(f)]
        st_rf = rf_split_thresholds(g, rr, step)
        share = rf_direction_share(g)
        rec.update({"RF_Weight_Stress_Lower_%": share["lower"], "RF_Weight_Stress_Upper_%": share["upper"]})
        pr = prune_rf_rule(rf_own_rule_parts(g, step), boot, f)
        own = pr["rule"]
        sta_dirs = set(rr["Direction"].astype(str))
        if own:
            rec.update({"RF_Primary_Direction": pr["primary"][0],
                        "RF_Primary_Boot_Stability_%": pr["primary_stability"],     # reported, not used to exclude
                        "RF_Secondary_Proposed": (f"{'<=' if pr['secondary'][0] == 'lower' else '>='}{pr['secondary'][1]:g}"
                                                  if pr["secondary"] else ""),
                        "RF_Secondary_Boot_Stability_%": pr["secondary_stability"],
                        "RF_Secondary_Status": pr["secondary_status"]})
            rec.update({"RF_Rule_Type": "two-sided" if len(own) == 2 else "one-sided",
                        "RF_Rule": " or ".join(f"{'<=' if d == 'lower' else '>='}{v:g}" for d, v in sorted(own.items())),
                        "STa_Rule_Type": "two-sided" if len(sta_dirs) == 2 else "one-sided",
                        "RF_Directions_Match_STa": set(own) == sta_dirs,
                        "RF_Directions_In_STa_Rule": set(own) <= sta_dirs})
            for d, v in own.items():
                D = "Lower" if d == "lower" else "Upper"
                rec.update({f"RF_{D}_ST_RF": v, f"RF_{D}_Direction_Share_%": rf_own_rule_share(g, step, d, v)})
                if boot is not None and not boot.empty:
                    m = st_rf_margin(boot, f, d, v)
                    rec.update({f"RF_{D}_{k[6:]}": val for k, val in m.items()})   # RF_Lower_Margin_Low, ...
                    same = rr[rr["Direction"].astype(str).eq(d)]
                    if not same.empty and m["ST_RF_Margin_Low"] == m["ST_RF_Margin_Low"]:
                        r0 = same.iloc[0]
                        lo_i, hi_i = _margin(p3e, r0)
                        rec.update({
                            f"RF_{D}_STa_In_M_RF": bool(m["ST_RF_Margin_Low"] - 1e-9 <= float(r0["STa"]) <= m["ST_RF_Margin_High"] + 1e-9),
                            f"RF_{D}_M_Overlaps_M_RF": bool(max(lo_i, m["ST_RF_Margin_Low"]) <= min(hi_i, m["ST_RF_Margin_High"]) + 1e-9)})
        for _, r in rr.iterrows():
            side = "Lower" if r["Direction"] == "lower" else "Upper"
            lo, hi = _margin(p3e, r)
            inside = (x >= lo) & (x <= hi)
            v = st_rf.get(str(r["Direction"]), np.nan)
            if "Stress_Side" in g.columns:   # same-direction splits only
                same = g["Stress_Side"].astype(str).eq(str(r["Direction"])).to_numpy()
                ins_same = same & inside
                rec[f"{side}_SameDir_Weight_In_Margin_%"] = 100 * float(w[ins_same].sum() / w.sum())
                rec[f"{side}_Margin_Weight_SameDir_%"] = (100 * float(w[ins_same].sum() / w[inside].sum())
                                                          if w[inside].sum() > 0 else np.nan)
            rec.update({f"{side}_ST_RF": v,
                        f"{side}_ST_RF_minus_STa": v - float(r["STa"]),
                        f"{side}_ST_RF_In_Margin": bool(lo - 1e-9 <= v <= hi + 1e-9) if v == v else False})
            rec.update({f"{side}_STi": float(r["STi"]), f"{side}_Margin_Low": lo, f"{side}_Margin_High": hi,
                        f"{side}_STa": float(r["STa"]),
                        f"{side}_Split_Weight_In_Margin_%": 100 * float(w[inside].sum() / w.sum()),
                        f"{side}_Mode_minus_STa": float(mode) - float(r["STa"]),
                        f"{side}_Mode_In_Margin": bool(lo <= mode <= hi)})
        out.append(rec)
    return pd.DataFrame(out)


def _mark_st_rf(ax, st_rf: Dict[str, float], margin=None):
    for v in (st_rf or {}).values():
        if v == v:
            ax.axvline(v, color=C_RF, ls="-.", lw=1.8, zorder=5)
    if isinstance(margin, tuple):
        margin = {"_": margin}
    tr = ax.get_xaxis_transform()
    for k, mg in enumerate((margin or {}).values()):     # M_RF: bar with caps at the top, one per side
        if not mg or not all(m == m for m in mg):
            continue
        yb = 0.97 - 0.06 * k
        ax.plot([mg[0], mg[1]], [yb, yb], transform=tr, color=C_RF, lw=2.4,
                solid_capstyle="butt", zorder=6, clip_on=False)
        for m in mg:
            ax.plot([m, m], [yb - 0.03, yb + 0.03], transform=tr, color=C_RF, lw=1.6, zorder=6, clip_on=False)


def _draw_split_panel(ax, g: pd.DataFrame, rows: pd.DataFrame, p3e, step: float, title: str,
                      rf_margin=None, rf_rule: Optional[Dict[str, float]] = None):
    x, w = g["Split"].to_numpy(), g["Weight"].to_numpy()
    lo_x, hi_x = np.nanmin(x), np.nanmax(x)
    for _, r in rows.iterrows():
        a, b = _margin(p3e, r)
        lo_x, hi_x = min(lo_x, a, float(r["STa"])), max(hi_x, b, float(r["STa"]))
    edges = np.arange(math.floor(lo_x / step) * step - step / 2, math.ceil(hi_x / step) * step + step, step)
    h, e = np.histogram(x, bins=edges, weights=w / w.sum() * 100)
    ax.bar(e[:-1] + step / 2, h, width=step * 0.85, color=C_SPLIT, alpha=0.85, zorder=2, lw=0)
    st_rf = rf_rule or rf_own_rule(g, step) or rf_split_thresholds(g, rows, step)
    _mark_thresholds(ax, rows, p3e)
    _mark_st_rf(ax, st_rf, rf_margin)
    _panel_frame(ax, title)
    ax.set_title(_sta_label(rows, st_rf), loc="right", fontsize=FS_TICK + 1, pad=3)
    ax.set_ylabel("RF split weight (%)", fontsize=FS_TICK)


def plot_rf_splits(cases: List[dict], out_path: Path, p3e, unit_fn, step_fn, dpi=300,
                   ncols: Optional[int] = None) -> Path:
    """ncols=None: one row per experiment (all-experiment figure); ncols=k: main-text layout
    with k panels per row and the experiment name on the left of its block."""
    cases = order_cases(cases)
    cf = [(c, [f for f in c["features"] if f in set(c["splits"]["Feature"])]) for c in cases]
    fig, axes = _block_axes(cf, ncols) if ncols else _grid_axes(cf)
    for (c, feats), row_axes in zip(cf, axes):
        rules = _rules_rows(c["th"])
        for ax, f in zip(row_axes, feats):
            _draw_split_panel(ax, c["splits"][c["splits"]["Feature"].eq(f)],
                              rules[rules["Feature"].astype(str).eq(f)], p3e, step_fn(f),
                              f"{c['label']}: {cit.feature_title(f, unit_fn(f))}",
                              (c.get("rf_margin") or {}).get(f), (c.get("rf_rules") or {}).get(f))
    if ncols:
        _first_column_ylabels(axes)
    h = [Patch(color=C_SPLIT, label="RF split weight"),
         Line2D([], [], color="black", ls=":", lw=1.3, label="STᵢ"),
         Patch(color=MARGIN_FILL, label="M"),
         Line2D([], [], color="black", lw=2.2, label="STₐ"),
         Line2D([], [], color=C_RF, ls="-.", lw=1.8, label="ST$_{\\mathrm{RF}}$")]
    if any(c.get("rf_margin") for c in cases):
        h += [Line2D([], [], color=C_RF, lw=2.4, marker="|", markersize=9, markeredgewidth=1.6,
                     label="M$_{\\mathrm{RF}}$")]
    fig.legend(handles=h, loc="outside lower center", ncol=min(len(h), 3) if ncols else len(h),
               frameon=False, fontsize=FS_LEG)
    cit._resolve_title_overlaps(fig)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return Path(out_path)


# --------------------------------------------------------------------------- #
# B) skill as a function of the threshold
# --------------------------------------------------------------------------- #
def skill_curve(regional: pd.DataFrame, feature: str, direction: str, step: float, evaluate) -> pd.DataFrame:
    v = pd.to_numeric(regional[feature], errors="coerce").dropna()
    lo = math.floor(v.min() / step) * step - step
    hi = math.ceil(v.max() / step) * step + step
    rows = []
    for t in np.round(np.arange(lo, hi + step / 2, step), 10):
        e = evaluate(regional, feature, {direction: float(t)})
        tp = e["Low_Stress_Hits"]
        fp = e["Normal_Stress_Hits"] + e["High_Stress_Hits"]
        fn = e["Low_N"] - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        rows.append({"Threshold": float(t), "Class_Balanced_Alignment": 100 * e["Class_Balanced_Alignment"],
                     "Low_F1": 100 * f1, "Low_Hits": tp, "Low_N": e["Low_N"],
                     "Meets_Min_Low_Support": bool(e["Meets_Min_Low_Support"]),
                     "NonLow_Flagged": fp})
    return pd.DataFrame(rows)


def skill_at(curve: pd.DataFrame, t: float) -> dict:
    """Skill of the one-sided rule at threshold t (nearest grid value)."""
    if t != t or curve.empty:
        return {"Class_Balanced_Alignment": np.nan, "Low_F1": np.nan, "Meets_Min_Low_Support": False}
    return curve.iloc[(curve["Threshold"] - t).abs().argmin()].to_dict()


def skill_summary_row(curve: pd.DataFrame, r, p3e, st_rf: float = np.nan) -> dict:
    lo, hi = _margin(p3e, r)
    sta = float(r["STa"])
    elig = curve[curve["Meets_Min_Low_Support"]]
    pool = elig if not elig.empty else curve
    best_val = pool["Class_Balanced_Alignment"].max()
    best = pool[np.isclose(pool["Class_Balanced_Alignment"], best_val)].copy()
    best["_d"] = (best["Threshold"] - float(r["STi"])).abs()
    opt = best.sort_values("_d").iloc[0]
    at = curve.iloc[(curve["Threshold"] - sta).abs().argmin()]
    in_m = curve[(curve["Threshold"] >= lo - 1e-9) & (curve["Threshold"] <= hi + 1e-9)]
    return {"Feature": r["Feature"], "Direction": r["Direction"], "STi": float(r["STi"]),
            "Margin_Low": lo, "Margin_High": hi, "STa": sta,
            "STa_Balanced_%": float(at["Class_Balanced_Alignment"]), "STa_Low_F1_%": float(at["Low_F1"]),
            "Unconstrained_Optimum": float(opt["Threshold"]),
            "Optimum_Balanced_%": float(opt["Class_Balanced_Alignment"]), "Optimum_Low_F1_%": float(opt["Low_F1"]),
            "All_Optimal_Thresholds": ", ".join(f"{t:g}" for t in best["Threshold"]),
            "Optimum_In_Margin": bool(((best["Threshold"] >= lo - 1e-9) & (best["Threshold"] <= hi + 1e-9)).any()),
            "Skill_Cost_Of_Margin_%": float(opt["Class_Balanced_Alignment"] - at["Class_Balanced_Alignment"]),
            "Best_In_Margin_Balanced_%": float(in_m["Class_Balanced_Alignment"].max()) if not in_m.empty else np.nan,
            "STa_Meets_Min_Low_Support": bool(at["Meets_Min_Low_Support"]),
            "ST_RF": st_rf,
            "ST_RF_Balanced_%": float(skill_at(curve, st_rf)["Class_Balanced_Alignment"]),
            "ST_RF_Low_F1_%": float(skill_at(curve, st_rf)["Low_F1"]),
            "ST_RF_Meets_Min_Low_Support": bool(skill_at(curve, st_rf)["Meets_Min_Low_Support"])}


def _draw_skill_panel(ax, curves: Dict[str, pd.DataFrame], rows: pd.DataFrame, summ: List[dict], p3e, title,
                      st_rf: Optional[Dict[str, float]] = None, rf_margin=None):
    styles = {"lower": "-", "upper": "-"}
    for d, cur in curves.items():
        ax.plot(cur["Threshold"], cur["Class_Balanced_Alignment"], color=C_BAL, lw=1.6, ls=styles[d], zorder=3,
                drawstyle="steps-mid")
        ax.plot(cur["Threshold"], cur["Low_F1"], color=C_F1, lw=1.3, ls="--", zorder=3, drawstyle="steps-mid")
        bad = cur[~cur["Meets_Min_Low_Support"]]
        ax.scatter(bad["Threshold"], bad["Class_Balanced_Alignment"], s=8, color="#9a9a9a", zorder=4)
        if len(curves) > 1:   # two-sided indicator: say which curve is which rule
            k = cur["Class_Balanced_Alignment"].idxmax()
            ax.annotate(f"{_sym(d)} rule", (cur.loc[k, "Threshold"], cur.loc[k, "Class_Balanced_Alignment"]),
                        xytext=(0, 9), textcoords="offset points", ha="center", fontsize=FS_TICK,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=7)
    _mark_thresholds(ax, rows, p3e)
    _mark_st_rf(ax, st_rf, rf_margin)
    for d, v in (st_rf or {}).items():      # skill at ST_RF (shown when ST_RF's direction has a curve)
        if v == v and d in curves:
            k = skill_at(curves[d], v)
            ax.scatter([v], [k["Class_Balanced_Alignment"]], marker="D", s=34, color=C_RF,
                       edgecolor="white", linewidth=0.6, zorder=6)
    for s in summ:
        ax.scatter([s["Unconstrained_Optimum"]], [s["Optimum_Balanced_%"]], marker="*", s=150,
                   color="#d62728", edgecolor="white", linewidth=0.6, zorder=6)
    ax.set_ylim(0, 105)
    _panel_frame(ax, title)
    ax.set_title(_sta_label(rows, st_rf), loc="right", fontsize=FS_TICK + 1, pad=3)
    ax.set_ylabel("Skill (%)", fontsize=FS_TICK)


def plot_skill_curves(cases: List[dict], out_path: Path, p3e, unit_fn, dpi=300,
                      ncols: Optional[int] = None) -> Path:
    """ncols as in plot_rf_splits."""
    cases = order_cases(cases)
    cf = [(c, [f for f in c["features"] if f in c["curves"]]) for c in cases]
    fig, axes = _block_axes(cf, ncols) if ncols else _grid_axes(cf)
    for (c, feats), row_axes in zip(cf, axes):
        rules = _rules_rows(c["th"])
        for ax, f in zip(row_axes, feats):
            _draw_skill_panel(ax, c["curves"][f], rules[rules["Feature"].astype(str).eq(f)],
                              [s for s in c["summary"] if s["Feature"] == f], p3e,
                              f"{c['label']}: {cit.feature_title(f, unit_fn(f))}",
                              (c.get("st_rf") or {}).get(f), (c.get("rf_margin") or {}).get(f))
    if ncols:
        _first_column_ylabels(axes)
    h = [Line2D([], [], color=C_BAL, lw=1.6, label="Class-balanced alignment"),
         Line2D([], [], color=C_F1, lw=1.3, ls="--", label="Low F1"),
         Line2D([], [], marker="o", ls="", color="#9a9a9a", markersize=4, label="< 50 % of Low years detected"),
         Line2D([], [], marker="*", ls="", color="#d62728", markersize=11, label="Skill maximum"),
         Line2D([], [], color="black", ls=":", lw=1.3, label="STᵢ"),
         Patch(color=MARGIN_FILL, label="M"),
         Line2D([], [], color="black", lw=2.2, label="STₐ")]
    if any(c.get("st_rf") for c in cases):
        h += [Line2D([], [], color=C_RF, ls="-.", lw=1.8, marker="D", markersize=5,
                     markeredgecolor="white", label="ST$_{\\mathrm{RF}}$ and its skill")]
    if any(c.get("rf_margin") for c in cases):
        h += [Line2D([], [], color=C_RF, lw=2.4, marker="|", markersize=9, markeredgewidth=1.6,
                     label="M$_{\\mathrm{RF}}$")]
    fig.legend(handles=h, loc="outside lower center", ncol=3 if ncols else 5, frameon=False, fontsize=FS_LEG)
    cit._resolve_title_overlaps(fig)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return Path(out_path)


# --------------------------------------------------------------------------- #
# C) STa vs ST_RF (and STi): same rules, same data, same scoring
# --------------------------------------------------------------------------- #
METHODS = ("STi", "ST_RF", "STa")


def _rule_hits(view: pd.DataFrame, feature: str, rule: Dict[str, float], hit_fn) -> np.ndarray:
    """Year-by-year: does the (one- or two-sided OR) rule flag stress? Uses the pipeline's own
    feature_rule_hit, so rounding and the OR logic are exactly those of the STa evaluation."""
    return np.array([bool(hit_fn(v, rule)) for v in pd.to_numeric(view[feature], errors="coerce")])


def _binary_scores(pred_low: np.ndarray, is_low: np.ndarray) -> dict:
    tp = int((pred_low & is_low).sum()); fp = int((pred_low & ~is_low).sum())
    fn = int((~pred_low & is_low).sum()); tn = int((~pred_low & ~is_low).sum())
    rec = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"Low_Hits": tp, "Low_N": tp + fn, "False_Alarms": fp, "NonLow_N": fp + tn,
            "Low_Recall_%": 100 * rec, "Low_Precision_%": 100 * prec if prec == prec else np.nan,
            "Low_F1_%": 100 * f1 if f1 == f1 else np.nan,
            "Balanced_Accuracy_%": 100 * (rec + spec) / 2 if rec == rec and spec == spec else np.nan}


def compare_methods(view: pd.DataFrame, feats: List[str], rules: Dict[str, Dict[str, Dict[str, float]]],
                    evaluate, hit_fn, half_round, at_least_half: bool = True):
    """Score STi, ST_RF and STa rules identically on the regional series (Dataset B).

    rules[method][feature] = {"lower": value, "upper": value} (only the rule's own sides).
    Per indicator: the combined rule, class-balanced alignment (same function as the
    STa selection), >=50 % Low support, Low F1. Multivariate: majority voting over the
    selected indicators exactly as in the pipeline (Low if K >= ceil(N/2), or > N/2 when
    at_least_half is False), Low vs Non-low. An indicator without a valid rule counts as
    "not crossed" but stays in N."""
    is_low = view["_P3_Class"].astype(str).eq("Sh").to_numpy()
    per_rule, votes = [], {}
    for m in METHODS:
        hits = []
        for f in feats:
            rule = {d: v for d, v in (rules.get(m, {}).get(f) or {}).items() if v == v}
            if not rule:
                hits.append(np.zeros(len(view), dtype=bool))
                per_rule.append({"Feature": f, "Method": m, "Rule": "", "Valid": False})
                continue
            h = _rule_hits(view, f, rule, hit_fn)
            hits.append(h)
            e = evaluate(view, f, rule)
            sc = _binary_scores(h, is_low)
            per_rule.append({"Feature": f, "Method": m, "Valid": True,
                             "Rule": " or ".join(f"{'<=' if d == 'lower' else '>='}{half_round(v):g}"
                                                 for d, v in sorted(rule.items())),
                             "Class_Balanced_%": 100 * e["Class_Balanced_Alignment"],
                             "Meets_Min_Low_Support": bool(e["Meets_Min_Low_Support"]),
                             "Low_F1_%": sc["Low_F1_%"], "Low_Recall_%": sc["Low_Recall_%"],
                             "False_Alarms": sc["False_Alarms"]})
        k = np.sum(hits, axis=0)
        n = len(feats)
        required = math.ceil(0.5 * n) if at_least_half else math.floor(0.5 * n) + 1
        pred = k >= required
        votes[m] = {"Method": m, "N_Indicators": len(feats), **_binary_scores(pred, is_low)}
    return pd.DataFrame(per_rule), pd.DataFrame(list(votes.values()))
