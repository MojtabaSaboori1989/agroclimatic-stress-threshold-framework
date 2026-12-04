"""Reviewer-3 threshold checks from EXISTING results (no bootstraps, no SHAP).

A) RF-learned thresholds vs STi / M / STa
B) Skill as a function of the threshold vs STa

Usage (from the package folder):
    python make_threshold_checks.py                    # every experiment in results/
    python make_threshold_checks.py --cases NF NNL
    python make_threshold_checks.py --only skill       # or: --only rf
    python make_threshold_checks.py --no-master        # use saved Dataset A/B only

With the master workbooks in master_datasets/, Dataset A/B are rebuilt in memory, so
the refitted RF and the yield classes are exactly those of the original run (the
refitted OOB R² is checked against the saved value).

Outputs
    results/<CASE>/07_threshold_checks/<CASE>_RF_split_thresholds.xlsx  (all splits + summary)
    results/<CASE>/07_threshold_checks/<CASE>_STa_skill_curves.xlsx     (curves + summary)
    results/RF_split_thresholds_all.png        one row per experiment (geographic order)
    results/STa_skill_curves_all.png           one row per experiment
    results/Threshold_checks_summary.xlsx      both summaries, all experiments
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

import config as cfg
import stress_threshold_pipeline as p
import threshold_engine as p3e
import rf_observed_vs_predicted as rop
import threshold_checks as tc
from region_order import order_regions


def _regional(case_dir: Path, master_path):
    if master_path is not None and Path(master_path).exists():
        master, _, _ = p.read_master_workbook(Path(master_path))
        with tempfile.TemporaryDirectory() as tmp:
            _, raw_a, _, _, regional = p.build_data_layers(master, case_dir.name, Path(tmp))
        return regional, raw_a
    d1 = case_dir / "01_data"
    return (pd.read_excel(d1 / "DatasetB_regional_weighted_and_yield_classes.xlsx"),
            pd.read_excel(d1 / "DatasetA_province_year_nonstandardized.xlsx"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(cfg.RESULTS_DIR))
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--only", choices=["rf", "skill"], default=None)
    ap.add_argument("--no-master", action="store_true")
    ap.add_argument("--rf-boot", type=int, default=int(getattr(cfg, "N_BOOTSTRAPS", 100)),
                    help="bootstrap RFs for the ST_RF margin (same replicates as the PDP margin); 0 = no margin")
    a = ap.parse_args()

    root = Path(a.results)
    cases = a.cases or [c.name for c in root.iterdir()
                        if (c / "03_thresholds" / "STi_STa_summary.xlsx").exists()]
    cases = order_regions(cases)
    if not cases:
        raise SystemExit(f"No experiments with 03_thresholds/STi_STa_summary.xlsx found in {root.resolve()}. "
                         "Point --results at the folder that holds the experiment folders (e.g. results).")
    print(f"Experiments: {', '.join(cases)}")
    masters = {} if a.no_master or not Path(cfg.MASTER_DIR).exists() else p.discover_masters(cfg.MASTER_DIR)
    labels = getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {}
    unit_fn = p.get_feature_unit
    step_fn = p3e._sta_candidate_step

    rf_cases, sk_cases, rf_summ, sk_summ = [], [], [], []
    cmp_r_all, cmp_v_all = [], []
    for r in cases:
        d = root / r
        out = d / "07_threshold_checks"
        out.mkdir(parents=True, exist_ok=True)
        th = pd.read_excel(d / "03_thresholds" / "STi_STa_summary.xlsx")
        feats = pd.read_excel(d / "02_feature_selection" / "feature_set_selection.xlsx",
                              sheet_name="Selected Features").sort_values("Rank")["Feature"].astype(str).tolist()
        regional, raw_a = _regional(d, masters.get(r))
        lab = labels.get(r, r)

        if a.only in (None, "rf"):
            rf, std_a, _, _ = rop.refit_selected_model_from_saved(d, masters.get(r) if not a.no_master else None)
            conv = p.pooled_conversion_stats(raw_a.copy(), feats)
            splits = tc.rf_split_table(rf, feats, conv)
            boot = pd.DataFrame()
            boot_file = out / f"{r}_ST_RF_bootstrap.xlsx"
            if a.rf_boot > 0:
                saved_b = pd.read_excel(boot_file) if boot_file.exists() else pd.DataFrame()
                if (not saved_b.empty and saved_b["Seed"].nunique() == a.rf_boot
                        and saved_b.get("Rule_Version", pd.Series(dtype=str)).astype(str).eq(tc.RF_RULE_VERSION).all()):
                    boot = saved_b                              # reuse: refitting 100 RFs takes a while
                    print(f"[{r}] ST_RF margin: reusing {a.rf_boot} saved bootstrap replicates")
                else:
                    params, _, _ = rop._selected_params_and_features(d / "02_feature_selection", r)
                    print(f"[{r}] ST_RF margin: refitting {a.rf_boot} bootstrap RFs (same replicates as the PDP margin)...")
                    boot = tc.bootstrap_st_rf(std_a[feats].astype(float), std_a["Detrended_Yield"].astype(float),
                                              params, feats, conv, step_fn, a.rf_boot,
                                              int(cfg.RANDOM_STATE) + 9_000_000, int(getattr(cfg, "BOOTSTRAP_N_JOBS", -1)))
                    boot.to_excel(boot_file, index=False)
            summ = tc.rf_split_summary(splits, th, p3e, step_fn, boot)
            summ.insert(0, "Region", r)
            with pd.ExcelWriter(out / f"{r}_RF_split_thresholds.xlsx") as w:
                summ.to_excel(w, sheet_name="Summary", index=False)
                splits.to_excel(w, sheet_name="All splits", index=False)
            rf_summ.append(summ)
            rf_margin, rf_rules = {}, {}
            for _, row in summ.iterrows():
                f_ = str(row["Feature"])
                rule = {d: float(row[f"RF_{D}_ST_RF"]) for d, D in (("lower", "Lower"), ("upper", "Upper"))
                        if f"RF_{D}_ST_RF" in row and row[f"RF_{D}_ST_RF"] == row[f"RF_{D}_ST_RF"]}
                if rule:
                    rf_rules[f_] = rule
                mg = {d: (float(row[f"RF_{D}_Margin_Low"]), float(row[f"RF_{D}_Margin_High"]))
                      for d, D in (("lower", "Lower"), ("upper", "Upper"))
                      if f"RF_{D}_Margin_Low" in row and row[f"RF_{D}_Margin_Low"] == row[f"RF_{D}_Margin_Low"]}
                if mg:
                    rf_margin[f_] = mg
            rf_cases.append({"region": r, "label": lab, "features": feats, "th": th, "splits": splits,
                             "rf_margin": rf_margin, "rf_rules": rf_rules})
        else:
            # skill only: reuse the splits saved by an earlier run (for ST_RF), if there are any
            saved = out / f"{r}_RF_split_thresholds.xlsx"
            splits = pd.read_excel(saved, sheet_name="All splits") if saved.exists() else None
            rf_margin, rf_rules = {}, {}
            if saved.exists():
                sm = pd.read_excel(saved, sheet_name="Summary")
                for _, row in sm.iterrows():
                    f_ = str(row["Feature"])
                    rule = {d: float(row[f"RF_{D}_ST_RF"]) for d, D in (("lower", "Lower"), ("upper", "Upper"))
                            if f"RF_{D}_ST_RF" in sm.columns and row[f"RF_{D}_ST_RF"] == row[f"RF_{D}_ST_RF"]}
                    if rule:
                        rf_rules[f_] = rule
                    mg = {d: (float(row[f"RF_{D}_Margin_Low"]), float(row[f"RF_{D}_Margin_High"]))
                          for d, D in (("lower", "Lower"), ("upper", "Upper"))
                          if f"RF_{D}_Margin_Low" in sm.columns and row[f"RF_{D}_Margin_Low"] == row[f"RF_{D}_Margin_Low"]}
                    if mg:
                        rf_margin[f_] = mg
            print(f"[{r}] RF splits: {len(splits)} splits over {splits['Tree'].nunique()} trees")

        if a.only in (None, "skill"):
            view = p._p3_class_view(regional)
            rules = th[th["Status"].astype(str).eq("OK")]
            st_rf = {}                       # feature -> {direction: ST_RF}
            bf = out / f"{r}_ST_RF_bootstrap.xlsx"
            boot_saved = pd.read_excel(bf) if bf.exists() else None
            if a.only == "skill" and splits is not None and "Stress_Side" not in splits.columns:
                print(f"[{r}] note: saved splits have no direction; run without --only once for directed ST_RF")
            if splits is not None:
                for f in feats:
                    g = splits[splits["Feature"].eq(f)]
                    rr = rules[rules["Feature"].astype(str).eq(f)]
                    if not g.empty and not rr.empty:
                        # independent RF rule: own threshold and own direction; falls back to the
                        # STa directions only for old split files without a stress side
                        # final rule from the RF summary; otherwise rebuilt with the same
                        # primary/secondary pruning, so a rejected secondary side is never restored
                        st_rf[f] = (rf_rules.get(f) or tc.final_rf_rule(g, step_fn(f), boot_saved, f)
                                    or tc.rf_split_thresholds(g, rr, step_fn(f)))
            curves, summ_rows, frames = {}, [], []
            for f in feats:
                rr = rules[rules["Feature"].astype(str).eq(f)]
                if rr.empty:
                    continue
                curves[f] = {}
                for _, row in rr.iterrows():
                    cur = tc.skill_curve(view, f, row["Direction"], step_fn(f), p._evaluate_v18_operational_rule)
                    curves[f][row["Direction"]] = cur
                    summ_rows.append(tc.skill_summary_row(cur, row, p3e,
                                                          st_rf.get(f, {}).get(row["Direction"], float("nan"))))
                    frames.append(cur.assign(Feature=f, Direction=row["Direction"]))
            summ = pd.DataFrame(summ_rows)
            summ.insert(0, "Region", r)
            # C) STa vs ST_RF vs STi, scored identically on Dataset B
            rule_sets = {"STi": {}, "STa": {}, "ST_RF": {}}
            for f in feats:
                rr = rules[rules["Feature"].astype(str).eq(f)]
                if rr.empty:
                    continue
                rule_sets["STi"][f] = {row["Direction"]: float(row["STi"]) for _, row in rr.iterrows()}
                rule_sets["STa"][f] = {row["Direction"]: float(row["STa"]) for _, row in rr.iterrows()}
                if f in st_rf:
                    rule_sets["ST_RF"][f] = dict(st_rf[f])      # ST_RF keeps its own direction
            used = [f for f in feats if f in rule_sets["STa"]]
            cmp_rules, cmp_vote = tc.compare_methods(view, used, rule_sets, p._evaluate_v18_operational_rule,
                                                     p.feature_rule_hit, p._half_round,
                                                     str(getattr(cfg, "VOTING_RULE", "AT_LEAST_HALF")) == "AT_LEAST_HALF")
            cmp_rules.insert(0, "Region", r)
            cmp_vote.insert(0, "Region", r)
            cmp_r_all.append(cmp_rules)
            cmp_v_all.append(cmp_vote)
            fmt = lambda m: cmp_vote.set_index("Method").loc[m, "Low_F1_%"]
            print(f"[{r}] majority-voting Low F1:  STa {fmt('STa'):.0f}%  |  ST_RF {fmt('ST_RF'):.0f}%  |  STi {fmt('STi'):.0f}%")
            with pd.ExcelWriter(out / f"{r}_STa_skill_curves.xlsx") as w:
                summ.to_excel(w, sheet_name="Summary", index=False)
                pd.concat(frames, ignore_index=True).to_excel(w, sheet_name="Skill curves", index=False)
                cmp_rules.to_excel(w, sheet_name="Method comparison", index=False)
                cmp_vote.to_excel(w, sheet_name="Majority voting", index=False)
            sk_summ.append(summ)
            sk_cases.append({"region": r, "label": lab, "features": feats, "th": th, "curves": curves,
                             "summary": summ_rows, "st_rf": st_rf, "rf_margin": rf_margin})
            n_in = int(summ["Optimum_In_Margin"].sum())
            print(f"[{r}] skill curves: unconstrained optimum inside the margin for {n_in}/{len(summ)} rules")

    dpi = int(getattr(cfg, "FIGURE_DPI", 300))
    if rf_cases:
        print("[all]", tc.plot_rf_splits(rf_cases, root / "RF_split_thresholds_all.png", p3e, unit_fn, step_fn, dpi))
    if sk_cases:
        print("[all]", tc.plot_skill_curves(sk_cases, root / "STa_skill_curves_all.png", p3e, unit_fn, dpi))
    with pd.ExcelWriter(root / "Threshold_checks_summary.xlsx") as w:
        if rf_summ:
            pd.concat(rf_summ, ignore_index=True).to_excel(w, sheet_name="RF split thresholds", index=False)
        if sk_summ:
            pd.concat(sk_summ, ignore_index=True).to_excel(w, sheet_name="Skill vs threshold", index=False)
        if cmp_r_all:
            pd.concat(cmp_r_all, ignore_index=True).to_excel(w, sheet_name="STa vs ST_RF (rules)", index=False)
            pd.concat(cmp_v_all, ignore_index=True).to_excel(w, sheet_name="STa vs ST_RF (voting)", index=False)
    print(f"[all] {root / 'Threshold_checks_summary.xlsx'}")


if __name__ == "__main__":
    main()
