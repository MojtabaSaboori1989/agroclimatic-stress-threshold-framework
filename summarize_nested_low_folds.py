"""Which features (and STa rules) were selected in the fully nested LOYO folds?

Reads saved outputs only (no refitting), for either validation:
    fully nested LOYO   <folder>/<EXP>/03_evaluation/FULLY_NESTED_LOYO_validation.xlsx
    fixed-signature     <folder>/<EXP>/04_evaluation/LOYO_fixed_features_validation.xlsx
    <nested>/<EXP>/01_data/DatasetB_regional_weighted_and_yield_classes.xlsx  (held-out values)
and, optionally, the FULL_DATA signature for comparison:
    <full>/<EXP>/02_feature_selection/fixed_selected_features.xlsx
    <full>/<EXP>/03_thresholds/STi_STa_summary.xlsx

run_pipeline.py builds this workbook automatically at the end of the fully nested
stage (config.BUILD_NESTED_LOW_FOLDS_SUMMARY). It can also be run on its own, e.g.
while the pipeline is still running (only completed experiments are summarised).

Usage
    python summarize_nested_low_folds.py --nested results_fully_nested --full results
    python summarize_nested_low_folds.py --nested results_fully_nested --full results --out nested_low_folds.xlsx
    python summarize_nested_low_folds.py --nested results --full results --level fixed   (fixed-signature LOYO)

Output workbook
    Low folds          one row per held-out Low year: fold features with their STa rules,
                       votes, votes short of Low, the held-out value vs STa of every
                       feature that was not crossed (gap on the 0.5 grid, nearest first),
                       prediction and overlap with the FULL_DATA features
    All folds          the same for every held-out year
    Feature frequency  per experiment and feature: how often it was selected in all folds
                       and in the Low folds, its fold STa range and its FULL_DATA STa
    False alarms vs PV are false alarms concentrated in Non-low years whose detrended
                       yield is below the FULL_DATA pivot value (PV)? Per experiment and
                       pooled: counts, FA rate below/above PV, one-sided Fisher exact p
                       (FA more frequent below PV),
                       Spearman rho of vote share vs (yield - PV) among Non-low years
    False alarm years  the false-alarm years with their detrended yield and PV
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["NF", "CF", "SF", "WhF", "NNL", "ENL", "WNL", "SNL", "WhNL"]
VALIDATION = Path("03_evaluation") / "FULLY_NESTED_LOYO_validation.xlsx"
FIXED_VALIDATION = Path("04_evaluation") / "LOYO_fixed_features_validation.xlsx"
KINDS = {  # level -> (relative file, year sheet)
    "nested": (VALIDATION, "Year-by-Year LOYO"),
    "fixed": (FIXED_VALIDATION, "Year-by-Year LOYO"),
}
OUT_NAMES = {
    "nested": "nested_low_folds_summary.xlsx",
    "fixed": "fixed_signature_low_folds_summary.xlsx",
}
_LEVEL = "auto"  # set by build_summary


def _validation_file(root: Path, exp: str):
    """(path, year-sheet name, level) of a fully nested LOYO or fixed-signature
    LOYO result (auto: first found in that order)."""
    kinds = list(KINDS) if _LEVEL == "auto" else [_LEVEL]
    for kind in kinds:
        rel, sheet = KINDS[kind]
        if (root / exp / rel).exists():
            return root / exp / rel, sheet, kind
    return None, None, None


def _normalise_years(years: pd.DataFrame) -> pd.DataFrame:
    """Map fixed-signature LOYO column names onto the nested ones."""
    y = years.copy()
    ren = {"Fixed_Features": "Selected_Features", "Fixed_k": "Selected_k",
           "Required_Hits": "Votes_Required"}
    for a, b in ren.items():
        if a in y.columns and b not in y.columns:
            y[b] = y[a]
    if "Aligned (k/n)" not in y.columns:
        hits = next((c for c in ("Stress_Hits", "LowRisk_Hits") if c in y.columns), None)
        if hits is not None:
            y["Aligned (k/n)"] = (y[hits].fillna(0).astype(int).astype(str) + "/"
                                  + y["Selected_k"].astype(int).astype(str))
    if "Status" in y.columns:
        y = y[y["Status"].astype(str).eq("OK")]
    return y
REGIONAL = Path("01_data") / "DatasetB_regional_weighted_and_yield_classes.xlsx"


def _half_round(x):
    """Same operational 0.5 grid as the pipeline's feature_rule_hit."""
    if x is None or pd.isna(x):
        return float("nan")
    base = math.floor(float(x))
    d = float(x) - base
    return float(base) if d < 0.25 else (base + 0.5 if d < 0.75 else float(base + 1))


def _gap(value, rows: pd.DataFrame):
    """Distance (feature units, 0.5 grid) the held-out value must move to cross STa.

    0 = crossed. For a two-sided rule the nearer side is used.
    Returns (gap, side symbol, rounded value, threshold) or None.
    """
    v = _half_round(value)
    if pd.isna(v):
        return None
    best = None
    for d, sym in (("lower", "≲"), ("upper", "≳")):
        r = rows[(rows["Direction"] == d) & rows["STa"].notna()]
        if r.empty:
            continue
        thr = _half_round(r["STa"].iloc[0])
        g = max(0.0, v - thr) if d == "lower" else max(0.0, thr - v)
        if best is None or g < best[0]:
            best = (g, sym, v, thr)
    return best


def _unit(feature: str) -> str:
    return "mm" if feature.upper().startswith("RX") else "day"


def _num(v: float) -> str:
    return f"{float(v):g}"


def _rule_text(rows: pd.DataFrame) -> str:
    """'≲x', '≳y' or '≲x or ≳y' from the OK lower/upper rows of one feature."""
    parts = []
    for d, sym in (("lower", "≲"), ("upper", "≳")):
        r = rows[(rows["Direction"] == d) & rows["STa"].notna()]
        if not r.empty:
            parts.append(f"{sym}{_num(r['STa'].iloc[0])}")
    return " or ".join(parts)


def _share(v):
    try:
        a, b = str(v).split("/")
        return int(a) / int(b)
    except Exception:
        return np.nan


def _fa_stats(name: str, d: pd.DataFrame) -> dict:
    """False alarms vs detrended yield below/above PV, among Non-low years."""
    nl = d[~d["Observed class"].astype(str).eq("Low") & d["Below PV"].notna()].copy()
    fa = nl["False alarm"].astype(bool)
    below = nl["Below PV"].astype(bool)
    out = {
        "Experiment": name,
        "Non-low years": len(nl),
        "False alarms": int(fa.sum()),
        "FA below PV": int((fa & below).sum()),
        "FA below PV (%)": round(100 * (fa & below).sum() / fa.sum(), 1) if fa.sum() else np.nan,
        "Non-low years below PV (%)": round(100 * below.mean(), 1) if len(nl) else np.nan,
        "FA rate below PV (%)": round(100 * fa[below].mean(), 1) if below.any() else np.nan,
        "FA rate above PV (%)": round(100 * fa[~below].mean(), 1) if (~below).any() else np.nan,
        "Median (yield - PV), FA": round(nl.loc[fa, "Yield - PV"].median(), 3) if fa.any() else np.nan,
        "Median (yield - PV), no FA": round(nl.loc[~fa, "Yield - PV"].median(), 3) if (~fa).any() else np.nan,
        "Fisher p (FA vs below PV)": np.nan,
        "Spearman rho (vote share vs yield - PV)": np.nan,
        "Spearman p": np.nan,
    }
    try:
        from scipy.stats import fisher_exact, spearmanr
        tab = [[int((fa & below).sum()), int((fa & ~below).sum())],
               [int((~fa & below).sum()), int((~fa & ~below).sum())]]
        if fa.any() and (~fa).any() and below.any() and (~below).any():
            out["Fisher p (FA vs below PV)"] = float(f"{fisher_exact(tab, alternative='greater')[1]:.2g}")
        ok = nl["Vote share"].notna() & nl["Yield - PV"].notna()
        if ok.sum() > 3:
            rho, p = spearmanr(nl.loc[ok, "Vote share"], nl.loc[ok, "Yield - PV"])
            out["Spearman rho (vote share vs yield - PV)"] = round(float(rho), 3)
            out["Spearman p"] = float(f"{p:.2g}")
    except ImportError:
        pass
    return out


def _split(s) -> list[str]:
    if pd.isna(s) or not str(s).strip():
        return []
    return [x.strip() for x in str(s).split(";") if x.strip()]


def _ok_rules(df: pd.DataFrame) -> pd.DataFrame:
    if "Status" in df.columns:
        df = df[df["Status"].astype(str).str.upper().eq("OK")]
    return df[df["Direction"].isin(["lower", "upper"])]


def _full_data(full_root: Path | None, exp: str):
    feats, rules = [], {}
    if full_root is None:
        return feats, rules
    f = full_root / exp / "02_feature_selection" / "fixed_selected_features.xlsx"
    if f.exists():
        feats = pd.read_excel(f)["Feature"].astype(str).tolist()
    t = full_root / exp / "03_thresholds" / "STi_STa_summary.xlsx"
    if t.exists():
        th = _ok_rules(pd.read_excel(t))
        rules = {ft: _rule_text(g) for ft, g in th.groupby("Feature")}
    return feats, rules


def summarize_experiment(nested_root: Path, full_root: Path | None, exp: str):
    xlsx, year_sheet, _kind = _validation_file(nested_root, exp)
    years = _normalise_years(pd.read_excel(xlsx, sheet_name=year_sheet))
    th = _ok_rules(pd.read_excel(xlsx, sheet_name="Fold Thresholds"))
    full_feats, full_rules = _full_data(full_root, exp)
    reg_file = nested_root / exp / REGIONAL
    regional = pd.read_excel(reg_file).set_index("Year") if reg_file.exists() else None

    fold_rows = []
    for _, r in years.iterrows():
        y = int(r["Year"])
        feats = _split(r.get("Selected_Features"))
        hits = set(_split(r.get("Hit_Features")))
        g = th[th["Heldout_Year"] == y]
        rules = {ft: _rule_text(gg) for ft, gg in g.groupby("Feature")}
        with_rules = [
            f"{ft} {rules[ft]} {_unit(ft)}" if rules.get(ft) else f"{ft} (no STa)"
            for ft in feats
        ]
        # Distance of the held-out year's value to each fold STa (not-crossed features)
        gaps = []
        if regional is not None and y in regional.index:
            for ft in feats:
                if ft in hits or ft not in regional.columns or ft not in rules or not rules[ft]:
                    continue
                res = _gap(regional.at[y, ft], g[g["Feature"] == ft])
                if res is not None:
                    gaps.append((res[0], ft, res))
        gaps.sort()
        required = r.get("Votes_Required")
        n_hits = len([f for f in feats if f in hits])
        short = (int(required) - n_hits) if pd.notna(required) else None
        gap_text = "; ".join(
            f"{ft} {_num(v)} vs {sym}{_num(t)} (gap {_num(gp)} {_unit(ft)})"
            for gp, ft, (_, sym, v, t) in gaps
        )
        row = {
            "Experiment": exp,
            "Held-out year": y,
            "Observed class": r.get("Fixed_FullData_Yield_Class", r.get("True_Class")),
            "Predicted": r.get("Predicted_Class"),
            "Correct": str(r.get("True_Class")) == str(r.get("Predicted_Class")),
            "k (fold)": r.get("Selected_k"),
            "Votes": r.get("Aligned (k/n)"),
            "Fold features with STa": "; ".join(with_rules),
            "Crossed (hit) features": "; ".join(f for f in feats if f in hits),
            "Not crossed": "; ".join(f for f in feats if f not in hits),
            "Votes short of Low": max(short, 0) if short is not None else None,
            "Not crossed: value vs STa (nearest first)": gap_text,
            "Nearest miss": (f"{gaps[0][1]} gap {_num(gaps[0][0])} {_unit(gaps[0][1])}" if gaps else ""),
        }
        # Held-out detrended yield vs the FULL_DATA pivot value (PV = mean Normal-class yield)
        dy = pv = np.nan
        if regional is not None and y in regional.index:
            dy = float(regional.at[y, "Detrended_Yield"]) if "Detrended_Yield" in regional.columns else np.nan
            pv = float(regional.at[y, "PV"]) if "PV" in regional.columns else np.nan
        obs_low = str(row["Observed class"]) == "Low"
        row.update({
            "Detrended yield": dy,
            "PV (FULL_DATA)": pv,
            "Yield - PV": dy - pv,
            "Below PV": (bool(dy < pv) if pd.notna(dy) and pd.notna(pv) else None),
            "False alarm": (not obs_low) and str(r.get("Predicted_Class")) == "Low",
            "Vote share": _share(r.get("Aligned (k/n)")),
        })
        if full_feats:
            shared = [f for f in feats if f in full_feats]
            row.update({
                "Shared with FULL_DATA": f"{len(shared)}/{len(feats)}",
                "Only in fold": "; ".join(f for f in feats if f not in full_feats),
                "FULL_DATA features not in fold": "; ".join(f for f in full_feats if f not in feats),
            })
        fold_rows.append(row)
    folds = pd.DataFrame(fold_rows)

    # Feature frequency across folds
    is_low = years["True_Class"].astype(str).eq("Low")
    n_all, n_low = len(years), int(is_low.sum())
    feats_all = sorted({f for s in years["Selected_Features"] for f in _split(s)} | set(full_feats))
    freq = []
    for ft in feats_all:
        sel = years["Selected_Features"].apply(lambda s: ft in _split(s))
        g = th[th["Feature"] == ft]
        rng = []
        for d, sym in (("lower", "≲"), ("upper", "≳")):
            v = g.loc[g["Direction"] == d, "STa"].dropna()
            if not v.empty:
                lo, hi = v.min(), v.max()
                rng.append(f"{sym} {_num(lo)}" + (f"–{_num(hi)}" if hi != lo else "")
                           + f" (n={len(v)})")
        freq.append({
            "Experiment": exp,
            "Feature": ft,
            "Selected in folds": f"{int(sel.sum())}/{n_all}",
            "Selected in folds (%)": round(100 * sel.mean(), 1),
            "Selected in Low folds": f"{int((sel & is_low).sum())}/{n_low}",
            "Fold STa range": "; ".join(rng),
            "In FULL_DATA": (ft in full_feats) if full_feats else None,
            "FULL_DATA STa": (f"{full_rules[ft]} {_unit(ft)}" if ft in full_rules else ""),
        })
    freq = pd.DataFrame(freq).sort_values(
        ["Selected in folds (%)", "Feature"], ascending=[False, True])
    return folds, freq


def build_summary(nested_root, full_root=None, out=None, order=None, verbose=True, level="auto"):
    """Write the Low-fold summary workbook; returns its path (None if nothing to do).

    Called automatically by run_pipeline.py after the fully nested stage, or from
    the command line (see the module docstring).
    """
    global _LEVEL
    _LEVEL = level
    nested_root = Path(nested_root)
    full_root = Path(full_root) if full_root else None
    if full_root is not None and not full_root.exists():
        full_root = None
    order = list(order) if order else ORDER
    exps = ([p.name for p in nested_root.iterdir() if p.is_dir() and _validation_file(nested_root, p.name)[0]]
            if nested_root.exists() else [])
    if not exps:
        if verbose:
            print(f"No {VALIDATION.as_posix()} or {FIXED_VALIDATION.as_posix()} found under {nested_root}")
        return None
    exps.sort(key=lambda e: (order.index(e) if e in order else len(order), e))

    all_folds, all_freq = [], []
    for e in exps:
        f, q = summarize_experiment(nested_root, full_root, e)
        all_folds.append(f)
        all_freq.append(q)
        if not verbose:
            continue
        low = f[f["Observed class"].astype(str).eq("Low")]
        print(f"\n=== {e}: {len(low)} Low held-out years ===")
        for _, r in low.iterrows():
            print(f"  {r['Held-out year']}  pred={r['Predicted']:<8} votes={r['Votes']}  "
                  f"short={r['Votes short of Low']}")
            print(f"      features : {r['Fold features with STa']}")
            if r["Not crossed: value vs STa (nearest first)"]:
                print(f"      not crossed: {r['Not crossed: value vs STa (nearest first)']}")
    folds = pd.concat(all_folds, ignore_index=True)
    freq = pd.concat(all_freq, ignore_index=True)
    low = folds[folds["Observed class"].astype(str).eq("Low")]
    fa_rows = [_fa_stats(e, folds[folds["Experiment"] == e]) for e in exps]
    fa_rows.append(_fa_stats("All", folds))
    fa_summary = pd.DataFrame(fa_rows)
    fa_years = folds[folds["False alarm"].astype(bool)][
        ["Experiment", "Held-out year", "Observed class", "Votes", "Detrended yield",
         "PV (FULL_DATA)", "Yield - PV", "Below PV", "Crossed (hit) features"]]
    if verbose:
        a = fa_summary.iloc[-1]
        print(f"\nFalse alarms: {a['False alarms']} | below PV: {a['FA below PV']} "
              f"({a['FA below PV (%)']}% vs {a['Non-low years below PV (%)']}% of Non-low years) | "
              f"Fisher p={a['Fisher p (FA vs below PV)']}")

    kinds = {_validation_file(nested_root, e)[2] for e in exps}
    kind = kinds.pop() if len(kinds) == 1 else "nested"
    out = Path(out) if out else nested_root / OUT_NAMES[kind]
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        low.to_excel(w, sheet_name="Low folds", index=False)
        folds.to_excel(w, sheet_name="All folds", index=False)
        freq.to_excel(w, sheet_name="Feature frequency", index=False)
        fa_summary.to_excel(w, sheet_name="False alarms vs PV", index=False)
        fa_years.to_excel(w, sheet_name="False alarm years", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "C2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 90)
    if verbose:
        print(f"\nSaved: {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nested", required=True,
                    help="results folder with the experiment subfolders (results_fully_nested or a "
                         "FULL_DATA/fixed-signature LOYO results folder)")
    ap.add_argument("--full", default=None, help="FULL_DATA results folder (e.g. results), optional")
    ap.add_argument("--out", default=None, help="output .xlsx (default: <folder>/<level>_low_folds_summary.xlsx)")
    ap.add_argument("--level", default="auto", choices=["auto", "nested", "fixed"],
                    help="which validation to summarise (default: auto-detect)")
    a = ap.parse_args()
    if build_summary(a.nested, a.full, a.out, level=a.level) is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
