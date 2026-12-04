"""How much does the held-out year leak into LOYO through SSA detrending?

In fixed-signature and fully nested LOYO, SSA detrending is applied once to the full
record (held-out year included) before the folds are built. This check repeats the
detrending for every fold WITHOUT the held-out year and compares the training data
with the canonical (full-record) version. Nothing is refit; only the master files are
read, so it takes seconds.

No-leak detrending per fold (held-out year h):
    interior year : the yield of h is replaced by linear interpolation of h-1 and h+1,
                    then SSA is refit on the (still continuous) series
    first/last year: h is dropped and SSA is refit on the shorter continuous series
This is done for the regional weighted series (classes, PV) and for every province
series (the RF target, Detrended_Yield of Dataset A).

Reported per fold and summarised per experiment:
    Training labels (nested style): P10/P90 from the training years only, canonical vs
        no-leak detrending -> number of training years whose Low/Normal/High label changes
    PV (nested style): mean detrended yield of the training-only Normal years
    PV (fixed-signature style): mean detrended yield of the training years that are
        Normal in the full-data classes (classes kept fixed)
    |delta PV| is compared with the spread of the canonical training PV across folds,
        i.e. the PV variation that LOYO already contains
    Regional detrended yield: max and mean |change| over the training years
    RF target (provinces): mean |change| of Detrended_Yield over training rows,
        relative to its standard deviation

Usage (from the package folder; uses config.py: MASTER_DIR, SSA settings, quantiles)
    python check_loyo_detrending_leakage.py
    python check_loyo_detrending_leakage.py --master-dir "C:\\...\\master_datasets" --out leakage.xlsx

Requires the same packages as the pipeline (pyts for the exact SSA).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
from stress_threshold_pipeline import (
    apply_region_province_order,
    assemble_aggregate_masters,
    build_regional_dataset,
    discover_masters,
    read_master_workbook,
    ssa_trend,
)

ORDER = ["NF", "CF", "SF", "WhF", "NNL", "ENL", "WNL", "SNL", "WhNL"]


def _classes(values: pd.Series):
    """Training-only Low/Normal/High labels and PV (same rule as the pipeline)."""
    p_low = float(values.quantile(float(cfg.LOWER_YIELD_QUANTILE)))
    p_high = float(values.quantile(float(cfg.UPPER_YIELD_QUANTILE)))
    lab = pd.Series("Normal", index=values.index)
    lab[values <= p_low] = "Low"
    lab[values >= p_high] = "High"
    normal = values[lab == "Normal"]
    return lab, (float(normal.mean()) if len(normal) else np.nan)


def _noleak_detrended(series: pd.Series, heldout: int) -> pd.Series:
    """Detrended values of the training years with the held-out year excluded from SSA."""
    s = series.sort_index().astype(float).copy()
    years = list(s.index)
    if heldout == years[0] or heldout == years[-1]:
        s = s.drop(heldout)
    else:
        s.loc[heldout] = np.nan
        s = s.interpolate(method="index")  # linear between the neighbouring years
    trend = pd.Series(ssa_trend(s.to_numpy(float)), index=s.index)
    det = s - trend
    return det.drop(heldout, errors="ignore")


def check_experiment(region: str, master_path: Path):
    master, _units, _msg = read_master_workbook(master_path)
    master = apply_region_province_order(master, region)
    regional = build_regional_dataset(master, []).set_index("Year")
    years = sorted(regional.index.astype(int))
    full_class = regional["Yield_Class"]
    det_full = regional["Detrended_Yield"]
    wy = regional["Weighted_Yield"]

    # Canonical province detrending (RF target)
    prov_canon, prov_raw = {}, {}
    for prov, g in master.groupby("Province", sort=False):
        g = g.sort_values("Year")
        y = pd.Series(g["Yield"].astype(float).values, index=g["Year"].astype(int).values)
        prov_raw[prov] = y
        prov_canon[prov] = y - ssa_trend(y.to_numpy(float))

    folds, changes = [], []
    for h in years:
        train = [y for y in years if y != h]
        canon_tr = det_full.loc[train]
        alt_tr = _noleak_detrended(wy, h).loc[train]
        d = (alt_tr - canon_tr).abs()

        lab_c, pv_c = _classes(canon_tr)
        lab_a, pv_a = _classes(alt_tr)
        changed = lab_c[lab_c != lab_a]
        for yr in changed.index:
            changes.append({"Experiment": region, "Held-out year": h, "Training year": int(yr),
                            "Label (full-record SSA)": lab_c[yr], "Label (no-leak SSA)": lab_a[yr]})

        normal_fixed = [y for y in train if full_class.loc[y] == "Normal"]
        pvf_c = float(canon_tr.loc[normal_fixed].mean())
        pvf_a = float(alt_tr.loc[normal_fixed].mean())

        # RF target: province detrended yield of the training rows
        rel = []
        for prov, y in prov_raw.items():
            if h not in y.index or len(y) < 6:
                continue
            tr_years = [t for t in y.index if t != h]
            c = prov_canon[prov].loc[tr_years]
            a = _noleak_detrended(y, h).loc[tr_years]
            sd = float(c.std(ddof=1))
            if sd > 0:
                rel.append(float((a - c).abs().mean()) / sd)

        folds.append({
            "Experiment": region,
            "Held-out year": h,
            "Position": "edge" if h in (years[0], years[-1]) else "interior",
            "Held-out full-data class": full_class.loc[h],
            "Training labels changed (nested style)": int(len(changed)),
            "Changes involving Low": int(((lab_c == "Low") ^ (lab_a == "Low")).sum()),
            "PV training-only, full-record SSA": pv_c,
            "PV training-only, no-leak SSA": pv_a,
            "|delta PV| (nested style)": abs(pv_a - pv_c),
            "PV fixed classes, full-record SSA": pvf_c,
            "PV fixed classes, no-leak SSA": pvf_a,
            "|delta PV| (fixed-signature style)": abs(pvf_a - pvf_c),
            "Regional detrended yield: max |delta|": float(d.max()),
            "Regional detrended yield: mean |delta|": float(d.mean()),
            "RF target: mean |delta| / SD (provinces)": float(np.mean(rel)) if rel else np.nan,
        })
    folds = pd.DataFrame(folds)

    pv_spread_sd = float(folds["PV training-only, full-record SSA"].std(ddof=1))
    pv_spread_rng = float(folds["PV training-only, full-record SSA"].max()
                          - folds["PV training-only, full-record SSA"].min())
    sd_det = float(det_full.std(ddof=1))
    summary = {
        "Experiment": region,
        "Years": len(years),
        "Folds with any training-label change": int((folds["Training labels changed (nested style)"] > 0).sum()),
        "Training-label changes (total)": int(folds["Training labels changed (nested style)"].sum()),
        "Changes involving Low (total)": int(folds["Changes involving Low"].sum()),
        "Training labels compared": int(len(years) * (len(years) - 1)),
        "Median |delta PV| (nested)": float(folds["|delta PV| (nested style)"].median()),
        "Max |delta PV| (nested)": float(folds["|delta PV| (nested style)"].max()),
        "SD of training PV across folds (existing)": pv_spread_sd,
        "Range of training PV across folds (existing)": pv_spread_rng,
        "Median |delta PV| / SD across folds": (float(folds["|delta PV| (nested style)"].median()) / pv_spread_sd
                                               if pv_spread_sd > 0 else np.nan),
        "Median |delta PV| (fixed-signature)": float(folds["|delta PV| (fixed-signature style)"].median()),
        "Max |delta PV| (fixed-signature)": float(folds["|delta PV| (fixed-signature style)"].max()),
        "SD of detrended yield": sd_det,
        "Median of max |delta detrended| / SD": float(folds["Regional detrended yield: max |delta|"].median()) / sd_det,
        "Median mean |delta detrended| / SD": float(folds["Regional detrended yield: mean |delta|"].median()) / sd_det,
        "RF target: median mean |delta| / SD": float(folds["RF target: mean |delta| / SD (provinces)"].median()),
    }
    return folds, pd.DataFrame(changes), summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master-dir", default=None, help="folder with the master files (default: config.MASTER_DIR)")
    ap.add_argument("--out", default="loyo_detrending_leakage_check.xlsx")
    a = ap.parse_args()

    master_dir = Path(a.master_dir) if a.master_dir else Path(cfg.MASTER_DIR)
    masters = discover_masters(master_dir)
    if not masters:
        raise SystemExit(f"No master files found in {master_dir}")
    masters = assemble_aggregate_masters(masters, cfg.ROOT / "generated_aggregate_masters")
    exps = sorted(masters, key=lambda e: (ORDER.index(e) if e in ORDER else len(ORDER), e))

    all_folds, all_changes, summaries = [], [], []
    for e in exps:
        f, c, s = check_experiment(e, masters[e])
        all_folds.append(f)
        all_changes.append(c)
        summaries.append(s)
        print(f"{e:5s} | folds with label change: {s['Folds with any training-label change']}/{s['Years']} "
              f"| label changes: {s['Training-label changes (total)']} of {s['Training labels compared']} "
              f"(Low: {s['Changes involving Low (total)']}) "
              f"| median |dPV| = {s['Median |delta PV| (nested)']:.3f} "
              f"vs SD of fold PV = {s['SD of training PV across folds (existing)']:.3f} "
              f"| RF target mean|d|/SD = {s['RF target: median mean |delta| / SD']:.3f}")
    summary = pd.DataFrame(summaries)
    tot = {
        "Experiment": "All",
        "Years": int(summary["Years"].sum()),
        "Folds with any training-label change": int(summary["Folds with any training-label change"].sum()),
        "Training-label changes (total)": int(summary["Training-label changes (total)"].sum()),
        "Changes involving Low (total)": int(summary["Changes involving Low (total)"].sum()),
        "Training labels compared": int(summary["Training labels compared"].sum()),
    }
    summary = pd.concat([summary, pd.DataFrame([tot])], ignore_index=True)

    out = Path(a.out)
    changes = pd.concat(all_changes, ignore_index=True) if any(len(c) for c in all_changes) else \
        pd.DataFrame(columns=["Experiment", "Held-out year", "Training year",
                              "Label (full-record SSA)", "Label (no-leak SSA)"])
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="Summary", index=False)
        pd.concat(all_folds, ignore_index=True).to_excel(w, sheet_name="Per fold", index=False)
        changes.to_excel(w, sheet_name="Label changes", index=False)
        from openpyxl.utils import get_column_letter
        for ws in w.book.worksheets:
            for i, col in enumerate(ws.columns, start=1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(9, width + 2), 45)
    print(f"\nSaved: {out}")
    t = summary.iloc[-1]
    print(f"All experiments: {t['Folds with any training-label change']} of {t['Years']} folds had a training-label "
          f"change; {t['Training-label changes (total)']} of {t['Training labels compared']} training labels changed "
          f"({t['Changes involving Low (total)']} involving Low).")


if __name__ == "__main__":
    main()
