"""Put FULL_DATA, fixed-signature LOYO and fully nested LOYO results side by side.

Reads saved outputs only (no refitting). Each --full / --fixed / --nested argument
is one or more folders; they are searched recursively, so the country folders can
be given directly, e.g.

    python compare_validation_levels.py ^
        --full   "C:\\paper 2\\...\\FULL_DATA and LOYO_fixedSignature\\Finland\\results" ^
                 "C:\\paper 2\\...\\FULL_DATA and LOYO_fixedSignature\\Netherlands\\results" ^
        --fixed  "C:\\paper 2\\...\\FULL_DATA and LOYO_fixedSignature\\Finland\\results" ^
                 "C:\\paper 2\\...\\FULL_DATA and LOYO_fixedSignature\\Netherlands\\results" ^
        --nested "C:\\paper 2\\...\\fully_nested\\finland\\results_fully_nested" ^
                 "C:\\paper 2\\...\\fully_nested\\netherlands\\results_fully_nested" ^
        --out validation_levels_comparison.xlsx

Files used per experiment (<EXP> = folder name above the evaluation folder):
    FULL_DATA         <EXP>/04_evaluation/alignment_results_with_metrics.xlsx  ("Data with Alignment")
    Fixed-signature   <EXP>/04_evaluation/LOYO_fixed_features_validation.xlsx  ("Year-by-Year LOYO")
    Fully nested      <EXP>/03_evaluation/FULLY_NESTED_LOYO_validation.xlsx    ("Year-by-Year LOYO")
Any level may be omitted.

Per experiment and level: Low years detected, false alarms, Low F1, weighted F1,
AUC of the vote share (hits/k, a threshold-free score) and exact label-permutation
p-values for Low F1 and AUC (the saved predictions are kept fixed and the Low labels
are permuted over all C(n, n_Low) assignments). For FULL_DATA the p-values are
in-sample and only descriptive. The observed classes must agree between levels;
any disagreement is reported in the "Class check" sheet.

Output: an .xlsx workbook and, if python-docx is installed, a Word table (.docx).
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["NF", "CF", "SF", "WhF", "NNL", "ENL", "WNL", "SNL", "WhNL"]
FINLAND = {"NF", "CF", "SF", "WhF"}
LEVELS = {
    "FULL_DATA": ("alignment_results_with_metrics.xlsx", "Data with Alignment", 1),
    "Fixed-signature LOYO": ("LOYO_fixed_features_validation.xlsx", "Year-by-Year LOYO", 0),
    "Fully nested LOYO": ("FULLY_NESTED_LOYO_validation.xlsx", "Year-by-Year LOYO", 0),
}
LEVEL_ARGS = {"FULL_DATA": "full", "Fixed-signature LOYO": "fixed", "Fully nested LOYO": "nested"}
MAX_EXACT = 300_000  # above this many label assignments, use Monte Carlo
N_MC = 50_000


# ----------------------------------------------------------------------------- reading
def _find(roots, filename):
    """{experiment: path}; experiment = folder above the evaluation folder."""
    out = {}
    for root in roots or []:
        root = Path(root)
        if not root.exists():
            print(f"WARNING: folder not found: {root}")
            continue
        for p in sorted(root.rglob(filename), key=lambda q: len(q.parts)):
            if p.name.startswith("~$"):
                continue
            exp = p.parent.parent.name
            out.setdefault(exp, p)  # shortest path wins
    return out


def _votes(s):
    try:
        a, b = str(s).split("/")
        return int(a), int(b)
    except Exception:
        return np.nan, np.nan


def _read_level(level, path):
    _, sheet, header = LEVELS[level]
    d = pd.read_excel(path, sheet_name=sheet, header=header)
    d = d[pd.to_numeric(d["Year"], errors="coerce").notna()].copy()
    d["Year"] = d["Year"].astype(int)
    if "True_Class" in d.columns:
        low = d["True_Class"].astype(str).eq("Low")
    else:
        low = d["Yield_Class"].astype(str).eq("Low")
    hit_col = next((c for c in ("Stress_Hits", "LowRisk_Hits", "Total_LowRisk") if c in d.columns), None)
    k_col = next((c for c in ("Selected_k", "Voting_Denominator_k", "Fixed_k") if c in d.columns), None)
    if hit_col and k_col:
        hits, k = d[hit_col].to_numpy(float), d[k_col].to_numpy(float)
    elif "Aligned (k/n)" in d.columns:
        hits, k = map(np.asarray, zip(*d["Aligned (k/n)"].map(_votes)))
    else:
        hits = k = np.full(len(d), np.nan)
    out = pd.DataFrame({
        "Year": d["Year"].values,
        "Observed_Low": low.values.astype(int),
        "Predicted_Low": d["Predicted_Class"].astype(str).eq("Low").values.astype(int),
        "Hits": np.asarray(hits, float),
        "k": np.asarray(k, float),
    })
    if "Status" in d.columns:
        out = out[d["Status"].astype(str).eq("OK").values]
    out["Vote_share"] = out["Hits"] / out["k"]
    return out.sort_values("Year").reset_index(drop=True)


# ----------------------------------------------------------------------------- metrics
def _f1(y, p):
    tp = int((y & p).sum())
    den = int(y.sum() + p.sum())
    return 2 * tp / den if den else 0.0


def _weighted_f1(y, p):
    f_low, f_non = _f1(y, p), _f1(1 - y, 1 - p)
    n_low = y.sum()
    return (f_low * n_low + f_non * (len(y) - n_low)) / len(y)


def _auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0 or np.isnan(s).any():
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def _label_sets(n, m, rng):
    total = math.comb(n, m)
    if total <= MAX_EXACT:
        for c in itertools.combinations(range(n), m):
            yield c
    else:
        for _ in range(N_MC):
            yield tuple(rng.choice(n, m, replace=False))


def _permutation(y, p, s, rng):
    n, m = len(y), int(y.sum())
    f_obs, a_obs = _f1(y, p), _auc(y, s)
    nf = na = cnt = 0
    for c in _label_sets(n, m, rng):
        yy = np.zeros(n, int)
        yy[list(c)] = 1
        cnt += 1
        nf += _f1(yy, p) >= f_obs - 1e-12
        if not np.isnan(a_obs):
            na += _auc(yy, s) >= a_obs - 1e-12
    return nf / cnt, (na / cnt if not np.isnan(a_obs) else np.nan)


def _metrics(d, rng):
    y = d["Observed_Low"].to_numpy(int)
    p = d["Predicted_Low"].to_numpy(int)
    s = d["Vote_share"].to_numpy(float)
    p_f1, p_auc = _permutation(y, p, s, rng)
    n_low = int(y.sum())
    ks = sorted(set(d["k"].dropna().astype(int)))
    return {
        "N years": len(y),
        "Low years": n_low,
        "Low detected": int((y & p).sum()),
        "False alarms": int(((1 - y) & p).sum()),
        "Non-low years": int(len(y) - n_low),
        "Low F1": _f1(y, p),
        "Weighted F1": _weighted_f1(y, p),
        "AUC (vote share)": _auc(y, s),
        "p (Low F1)": p_f1,
        "p (AUC)": p_auc,
        "k": "/".join(map(str, ks)),
    }


# ----------------------------------------------------------------------------- outputs
def _word_table(summary, pooled, out_docx):
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt, Cm
    except ImportError:
        print("python-docx not installed -> Word table skipped (pip install python-docx).")
        return None

    levels = [lv for lv in LEVELS if lv in summary["Level"].unique()]
    short = {"FULL_DATA": "FULL_DATA", "Fixed-signature LOYO": "Fixed-sig. LOYO",
             "Fully nested LOYO": "Fully nested LOYO"}
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2)
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(9)

    cap = doc.add_paragraph()
    cap.add_run("Table X. ").bold = True
    cap.add_run(
        "Majority-voting skill of the STₐ rules under three evaluation levels: FULL_DATA "
        "(in-sample), fixed-signature LOYO (feature identities and k fixed from the full "
        "record; RF, PDP, STᵢ and STₐ refit without the held-out year) and fully nested LOYO "
        "(the whole chain, including Spearman filtering, SHAP ranking and k, refit without the "
        "held-out year). Low detected = Low years predicted Low / observed Low years; FA = false "
        "alarms / Non-low years; AUC = area under the ROC curve of the vote share (hits/k). "
        "p-values from exact label permutation with the predictions kept fixed; FULL_DATA "
        "p-values are in-sample and descriptive only."
    )
    cols = ["Experiment", "Level", "Low detected", "FA", "Low F1", "Weighted F1", "AUC", "p (AUC)"]
    widths = [2.0, 3.4, 2.1, 1.9, 1.5, 2.0, 1.4, 1.6]
    rows = []
    for exp in summary["Experiment"].unique():
        for i, lv in enumerate(levels):
            r = summary[(summary["Experiment"] == exp) & (summary["Level"] == lv)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append([exp if i == 0 else "", short[lv],
                         f"{r['Low detected']}/{r['Low years']}", f"{r['False alarms']}/{r['Non-low years']}",
                         f"{r['Low F1']:.2f}", f"{r['Weighted F1']:.2f}",
                         "" if pd.isna(r["AUC (vote share)"]) else f"{r['AUC (vote share)']:.2f}",
                         "" if pd.isna(r["p (AUC)"]) else (f"{r['p (AUC)']:.3f}" if r["p (AUC)"] >= 0.001 else "<0.001")])
    for i, lv in enumerate(levels):
        r = pooled[pooled["Level"] == lv]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append(["All" if i == 0 else "", short[lv],
                     f"{r['Low detected']}/{r['Low years']}", f"{r['False alarms']}/{r['Non-low years']}",
                     f"{r['Median Low F1']:.2f}*", f"{r['Median Weighted F1']:.2f}*",
                     f"{r['Median AUC']:.2f}*", ""])

    t = doc.add_table(rows=1 + len(rows), cols=len(cols))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 567)))

    def border(cell, **edges):
        tcPr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        for edge, sz in edges.items():
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), "000000")
            b.append(e)
        tcPr.append(b)

    for j, (c, w) in enumerate(zip(cols, widths)):
        cell = t.rows[0].cells[j]
        cell.width = Cm(w)
        cell.text = ""
        run = cell.paragraphs[0].add_run(c)
        run.bold = True
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER
        border(cell, top=12, bottom=6)
    # last row of each experiment block (the next row starts a new experiment label)
    block_end = {i for i in range(1, len(rows)) if rows[i][0]}  # 0-based index of next block start
    n_pooled = sum(1 for lv in levels if not pooled[pooled["Level"] == lv].empty)
    for i, row in enumerate(rows, start=1):
        for j, (v, w) in enumerate(zip(row, widths)):
            cell = t.rows[i].cells[j]
            cell.width = Cm(w)
            cell.text = ""
            cell.paragraphs[0].add_run(v)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER
            if i == len(rows):
                border(cell, bottom=12)
            elif i == len(rows) - n_pooled:
                border(cell, bottom=6)
            elif i in block_end:
                border(cell, bottom=2)
    for r in t.rows:
        for c in r.cells:
            for par in c.paragraphs:
                par.paragraph_format.space_before = Pt(1)
                par.paragraph_format.space_after = Pt(1)
    note = doc.add_paragraph()
    note.add_run("* Median across experiments; counts are pooled.").italic = True
    doc.save(out_docx)
    return out_docx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", nargs="*", default=[], help="FULL_DATA results folder(s)")
    ap.add_argument("--fixed", nargs="*", default=[], help="fixed-signature LOYO results folder(s)")
    ap.add_argument("--nested", nargs="*", default=[], help="fully nested LOYO results folder(s)")
    ap.add_argument("--out", default="validation_levels_comparison.xlsx")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    found = {lv: _find(getattr(a, LEVEL_ARGS[lv]), LEVELS[lv][0]) for lv in LEVELS}
    exps = sorted({e for d in found.values() for e in d},
                  key=lambda e: (ORDER.index(e) if e in ORDER else len(ORDER), e))
    if not exps:
        raise SystemExit("No result files found. Check the folders given to --full / --fixed / --nested.")

    import os
    custom = bool(os.environ.get("PAPER2_CUSTOM_WORKSPACE"))
    rows, per_year, checks = [], [], []
    for exp in exps:
        data = {}
        for lv in LEVELS:
            if exp in found[lv]:
                data[lv] = _read_level(lv, found[lv][exp])
        print(f"{exp}: " + ", ".join(f"{lv} ({len(d)} y)" for lv, d in data.items()))
        # Observed classes must be identical between levels
        ref_lv = next(iter(data))
        ref = data[ref_lv].set_index("Year")["Observed_Low"]
        for lv, d in data.items():
            if lv == ref_lv:
                continue
            o = d.set_index("Year")["Observed_Low"]
            common = ref.index.intersection(o.index)
            diff = [int(y) for y in common if ref[y] != o[y]]
            checks.append({"Experiment": exp, "Compared": f"{ref_lv} vs {lv}",
                           "Common years": len(common),
                           "Years only in one level": len(ref.index.symmetric_difference(o.index)),
                           "Observed class differs (years)": "; ".join(map(str, diff)) or "none"})
            if diff:
                print(f"  WARNING {exp}: observed Low class differs between {ref_lv} and {lv} in {diff}")
        for lv, d in data.items():
            rows.append({"Experiment": exp, "Country": "Custom" if custom else ("Finland" if exp in FINLAND else "Netherlands"),
                         "Level": lv, **_metrics(d, rng), "Source": str(found[lv][exp])})
        py = None
        for lv, d in data.items():
            dd = d[["Year", "Observed_Low", "Hits", "k", "Predicted_Low"]].copy()
            dd[f"{lv} votes"] = dd["Hits"].astype("Int64").astype(str) + "/" + dd["k"].astype("Int64").astype(str)
            dd[f"{lv} predicted"] = np.where(dd["Predicted_Low"] == 1, "Low", "Non-low")
            dd = dd.rename(columns={"Observed_Low": f"_obs_{lv}"})[["Year", f"_obs_{lv}", f"{lv} votes", f"{lv} predicted"]]
            py = dd if py is None else py.merge(dd, on="Year", how="outer")
        obs_cols = [c for c in py.columns if c.startswith("_obs_")]
        obs = py[obs_cols].bfill(axis=1).iloc[:, 0]
        py = py.drop(columns=obs_cols)
        py.insert(0, "Observed", np.where(obs == 1, "Low", "Non-low"))
        py.insert(0, "Year", py.pop("Year"))
        py.insert(0, "Experiment", exp)
        lv_cols = [c for lv in LEVELS for c in (f"{lv} votes", f"{lv} predicted") if c in py.columns]
        py = py[["Experiment", "Year", "Observed"] + lv_cols].sort_values("Year")
        per_year.append(py)

    summary = pd.DataFrame(rows)
    pooled = []
    for lv in LEVELS:
        s = summary[summary["Level"] == lv]
        if s.empty:
            continue
        pooled.append({
            "Level": lv, "Experiments": len(s),
            "Low years": int(s["Low years"].sum()), "Low detected": int(s["Low detected"].sum()),
            "Non-low years": int(s["Non-low years"].sum()), "False alarms": int(s["False alarms"].sum()),
            "Pooled Low F1": 2 * s["Low detected"].sum()
            / (2 * s["Low detected"].sum() + (s["Low years"] - s["Low detected"]).sum() + s["False alarms"].sum()),
            "Median Low F1": s["Low F1"].median(), "Median Weighted F1": s["Weighted F1"].median(),
            "Median AUC": s["AUC (vote share)"].median(),
        })
    pooled = pd.DataFrame(pooled)
    wide = summary.pivot_table(index="Experiment", columns="Level",
                               values=["Low F1", "Weighted F1", "AUC (vote share)"], sort=False)
    wide = wide.reindex([e for e in exps if e in wide.index])
    wide = wide.reindex(columns=[(m, lv) for m in ("Low F1", "Weighted F1", "AUC (vote share)")
                                 for lv in LEVELS if (m, lv) in wide.columns])
    wide.columns = [f"{m} | {lv}" for m, lv in wide.columns]

    out = Path(a.out)
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summary.round(3).to_excel(w, sheet_name="Summary", index=False)
        pooled.round(3).to_excel(w, sheet_name="Pooled", index=False)
        wide.round(3).to_excel(w, sheet_name="Side by side")
        py_all = pd.concat(per_year, ignore_index=True)
        lv_cols = [c for lv in LEVELS for c in (f"{lv} votes", f"{lv} predicted") if c in py_all.columns]
        py_all[["Experiment", "Year", "Observed"] + lv_cols].to_excel(w, sheet_name="Per year", index=False)
        pd.DataFrame(checks).to_excel(w, sheet_name="Class check", index=False)
        from openpyxl.utils import get_column_letter
        for ws in w.book.worksheets:
            for i, col in enumerate(ws.columns, start=1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(9, width + 2), 60)
    print(f"\nSaved: {out}")
    docx = _word_table(summary, pooled, out.with_suffix(".docx"))
    if docx:
        print(f"Saved: {docx}")
    print("\n" + pooled.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
