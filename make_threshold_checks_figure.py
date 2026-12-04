"""Threshold-check figures for selected experiments (e.g. NF and NNL for the main text).

Redraws the two threshold-check figures from files that make_threshold_checks.py has
already saved; nothing is refitted or recomputed:
    <...>/<CASE>/03_thresholds/STi_STa_summary.xlsx
    <...>/<CASE>/02_feature_selection/feature_set_selection.xlsx
    <...>/<CASE>/07_threshold_checks/<CASE>_RF_split_thresholds.xlsx   (Summary + All splits)
    <...>/<CASE>/07_threshold_checks/<CASE>_STa_skill_curves.xlsx      (Summary + Skill curves)
Experiments may sit in different results folders (Finland and the Netherlands); all
sub-folders of --results are searched. Layout as the main-text PDP / density figures:
--ncols panels per row, each experiment on its own block of rows with its name on the
left; same panels, legend, ST_RF and M_RF as the all-experiment figures.

Usage (from the code folder):
    python make_threshold_checks_figure.py --results "C:\\...\\Finland\\results" "C:\\...\\Netherlands\\results" --cases NF NNL
Options:
    --kind rf | skill | both   (default both)
    --out  folder for the PNGs (default: the current folder)
Output:
    RF_split_thresholds_NF_NNL.png, STa_skill_curves_NF_NNL.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config as cfg
import stress_threshold_pipeline as p
import threshold_engine as p3e
import threshold_checks as tc


def _find_case(roots, case):
    hits = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            raise SystemExit(f"Folder not found: {root.resolve()}")
        if (root / case / "07_threshold_checks").is_dir():
            hits.append(root / case)
        hits += [d.parent for d in root.rglob("07_threshold_checks") if d.parent.name == case]
    hits = sorted(set(hits), key=lambda q: ("LOYO" in str(q).upper().replace("FULL_DATA AND LOYO", ""), len(str(q))))
    if not hits:
        raise SystemExit(f"{case}: no {case}/07_threshold_checks found under the given --results folders. "
                         "Run make_threshold_checks.py for that country first.")
    return hits[0]


def _rf_rules_and_margins(summ: pd.DataFrame):
    rules, margins = {}, {}
    for _, row in summ.iterrows():
        f = str(row["Feature"])
        rule = {d: float(row[f"RF_{D}_ST_RF"]) for d, D in (("lower", "Lower"), ("upper", "Upper"))
                if f"RF_{D}_ST_RF" in summ.columns and row[f"RF_{D}_ST_RF"] == row[f"RF_{D}_ST_RF"]}
        if rule:
            rules[f] = rule
        mg = {d: (float(row[f"RF_{D}_Margin_Low"]), float(row[f"RF_{D}_Margin_High"]))
              for d, D in (("lower", "Lower"), ("upper", "Upper"))
              if f"RF_{D}_Margin_Low" in summ.columns and row[f"RF_{D}_Margin_Low"] == row[f"RF_{D}_Margin_Low"]}
        if mg:
            margins[f] = mg
    return rules, margins


def load_case(d: Path):
    r = d.name
    out = d / "07_threshold_checks"
    th = pd.read_excel(d / "03_thresholds" / "STi_STa_summary.xlsx")
    feats = pd.read_excel(d / "02_feature_selection" / "feature_set_selection.xlsx",
                          sheet_name="Selected Features").sort_values("Rank")["Feature"].astype(str).tolist()
    lab = (getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {}).get(r, r)
    rf_file, sk_file = out / f"{r}_RF_split_thresholds.xlsx", out / f"{r}_STa_skill_curves.xlsx"

    rf_case = sk_case = None
    rules, margins = {}, {}
    if rf_file.exists():
        summ = pd.read_excel(rf_file, sheet_name="Summary")
        splits = pd.read_excel(rf_file, sheet_name="All splits")
        rules, margins = _rf_rules_and_margins(summ)
        rf_case = {"region": r, "label": lab, "features": feats, "th": th, "splits": splits,
                   "rf_margin": margins, "rf_rules": rules}
    if sk_file.exists():
        cur_all = pd.read_excel(sk_file, sheet_name="Skill curves")
        summ_rows = pd.read_excel(sk_file, sheet_name="Summary").to_dict("records")
        curves = {}
        for (f, dr), cur in cur_all.groupby(["Feature", "Direction"], sort=False):
            curves.setdefault(str(f), {})[str(dr)] = cur.drop(columns=["Feature", "Direction"]).reset_index(drop=True)
        sk_case = {"region": r, "label": lab, "features": feats, "th": th, "curves": curves,
                   "summary": summ_rows, "st_rf": rules, "rf_margin": margins}
    return rf_case, sk_case


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", default=[str(cfg.RESULTS_DIR)],
                    help="folder(s) holding the experiment folders, e.g. the Finland and Netherlands results")
    ap.add_argument("--cases", nargs="+", default=["NF", "NNL"])
    ap.add_argument("--kind", choices=["rf", "skill", "both"], default="both")
    ap.add_argument("--out", default=".")
    ap.add_argument("--ncols", type=int, default=3, help="panels per row (default 3)")
    a = ap.parse_args()

    rf_cases, sk_cases = [], []
    for c in a.cases:
        d = _find_case(a.results, c)
        rc, sc = load_case(d)
        print(f"[{c}] {d}")
        if rc is None and a.kind in ("rf", "both"):
            print(f"[{c}] note: no saved RF split results; run make_threshold_checks.py first")
        if sc is None and a.kind in ("skill", "both"):
            print(f"[{c}] note: no saved skill curves; run make_threshold_checks.py first")
        if rc is not None:
            rf_cases.append(rc)
        if sc is not None:
            sk_cases.append(sc)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(a.cases)
    dpi = int(getattr(cfg, "FIGURE_DPI", 300))
    if a.kind in ("rf", "both") and rf_cases:
        print("Written:", tc.plot_rf_splits(rf_cases, out / f"RF_split_thresholds_{tag}.png", p3e,
                                            p.get_feature_unit, p3e._sta_candidate_step, dpi, a.ncols))
    if a.kind in ("skill", "both") and sk_cases:
        print("Written:", tc.plot_skill_curves(sk_cases, out / f"STa_skill_curves_{tag}.png", p3e,
                                               p.get_feature_unit, dpi, a.ncols))


if __name__ == "__main__":
    main()
