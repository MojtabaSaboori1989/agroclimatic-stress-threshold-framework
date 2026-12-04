from pathlib import Path
import pandas as pd
import config as cfg
from stress_threshold_pipeline import (
    discover_masters,
    assemble_aggregate_masters,
    process_region,
    process_region_fully_nested,
    ensure_dir,
    normalized_run_mode,
)


def _run_all(masters, fn, out_root, label, audit_name="batch_run_audit.xlsx"):
    audit = []
    for i, (region, path) in enumerate(masters.items(), 1):
        print(f"\n### {label} {i}/{len(masters)}: {region} ###")
        try:
            fn(path, region, out_root)
            audit.append({"Region": region, "Master": str(path), "Mode": label, "Status": "COMPLETED", "Error": ""})
        except Exception as exc:
            audit.append({"Region": region, "Master": str(path), "Mode": label, "Status": "FAILED", "Error": repr(exc)})
            pd.DataFrame(audit).to_excel(Path(out_root) / audit_name, index=False)
            raise
        pd.DataFrame(audit).to_excel(Path(out_root) / audit_name, index=False)


def _cli():
    """Optional command-line overrides:
        --mode NESTED_LOYO           (overrides config.RUN_MODE)
        --experiments NF CF          (run only these experiments; overrides config.EXPERIMENTS)
    """
    import argparse
    ap = argparse.ArgumentParser(description="Paper-2 stress-threshold pipeline")
    ap.add_argument("--mode", default=None,
                    help="FULL_DATA | NESTED_LOYO | BOTH (overrides config.RUN_MODE)")
    ap.add_argument("--experiments", nargs="+", default=None,
                    help="run only these experiments, e.g. --experiments NF  or  --experiments WhF WhNL")
    return ap.parse_args()


def _write_low_folds_summary(root, label):
    if not bool(getattr(cfg, "BUILD_NESTED_LOW_FOLDS_SUMMARY", True)):
        return
    try:
        import summarize_nested_low_folds as snl
        out = snl.build_summary(
            root,
            full_root=cfg.RESULTS_DIR,  # used only if FULL_DATA results exist
            order=getattr(cfg, "REGION_DISPLAY_ORDER", None),
            verbose=False,
        )
        if out is not None:
            print(f"{label} Low-fold summary: {out}")
    except Exception as exc:  # reporting only; never stops the run
        print(f"WARNING {label} Low-fold summary failed: {exc!r}")


def main():
    args = _cli()
    from check_inputs import validate_inputs
    validate_inputs()
    if args.mode:
        cfg.RUN_MODE = args.mode
    selected = args.experiments or getattr(cfg, "EXPERIMENTS", None)
    if isinstance(selected, str):  # EXPERIMENTS = "NF" or "NF, CF" in config.py
        selected = [e for e in selected.replace(",", " ").split() if e]
    selected = [str(e).strip() for e in selected] if selected else None
    if selected:
        modes = [e for e in selected if e.upper().replace("-", "_") in {"FULL_DATA", "NESTED_LOYO", "BOTH"}]
        if modes:
            raise ValueError(
                f"{modes} is a run mode, not an experiment. In config.py set RUN_MODE = \"{modes[0]}\" "
                "and leave EXPERIMENTS = None (or list experiment names, e.g. EXPERIMENTS = [\"NF\"])."
            )
    run_mode = normalized_run_mode()
    if run_mode in {"FULL_DATA", "BOTH"}:
        ensure_dir(cfg.RESULTS_DIR)
    masters = discover_masters(cfg.MASTER_DIR)
    if not masters:
        raise FileNotFoundError(
            f"No files matching {cfg.MASTER_GLOB!r} were found in:\n{cfg.MASTER_DIR}"
        )

    generated_dir = cfg.ROOT / "generated_aggregate_masters"
    if selected:
        # Build only the aggregates that were asked for, so separate cmd windows never
        # write the same aggregate master at the same time.
        masters = assemble_aggregate_masters(masters, generated_dir, only=set(selected))
        unknown = [e for e in selected if e not in masters]
        if unknown:
            raise ValueError(
                f"Unknown or unavailable experiment(s) {unknown}. Available: {sorted(masters)} "
                f"(aggregates need all their part masters: {getattr(cfg, 'AGGREGATE_EXPERIMENT_GROUPS', {})})."
            )
        masters = {e: masters[e] for e in selected}
    else:
        masters = assemble_aggregate_masters(masters, generated_dir)
    audit_name = f"batch_run_audit_{'_'.join(selected)}.xlsx" if selected else "batch_run_audit.xlsx"

    print("=" * 96)
    print("Automatic stress-threshold workflow | FULL_DATA / fully nested LOYO")
    print(f"Country       : {cfg.COUNTRY} | yield quantiles = {cfg.LOWER_YIELD_QUANTILE}/{cfg.UPPER_YIELD_QUANTILE}")
    print(f"Master folder : {cfg.MASTER_DIR}")
    print("Feature order : full-data RF -> SHAP after Spearman filtering (generic experiments)")
    print("Candidate k   : selection rule 5,7,9 -> fallback 4,6,8 -> fallback 2,3")
    if getattr(cfg, "FIT_ALL_SUBSET_KS_FOR_REPORTING", False):
        print("Subset audit  : exhaustive reporting-only fits enabled (selection unchanged)")
    else:
        print("Subset audit  : stop after accepted tier; untested k have blank metrics")
    print("OFS v18       : OOB RMSE/R² practical equivalence + SHAP bootstrap-CI plateau")
    print("STa v18       : >=50% Low support where feasible, then max class-balanced alignment")
    print("Two-sided STa : lower/upper optimized jointly as the actual OR rule")
    print("Voting        : AT_LEAST_HALF; TFY reported for even k")
    print("RF tuning CV  : GroupKFold by Year; canonical Province+Year row order")
    print(f"Run mode      : {run_mode}")
    if run_mode in {"NESTED_LOYO", "BOTH"}:
        print(f"NESTED output : {getattr(cfg, 'NESTED_RESULTS_DIR', cfg.ROOT / 'results_fully_nested')}")
        print("NESTED detrend: SSA refit per fold with the held-out year excluded (interpolated)")
        print("NESTED LOYO   : per held-out year: yield percentiles/PV + Spearman + RF/SHAP + k + PDP/STi/STa (training years only)")
        print(f"NESTED workers: outer={cfg.FULLY_NESTED_OUTER_N_JOBS} | RF/fold={cfg.FULLY_NESTED_RF_N_JOBS} | bootstraps/fold={cfg.FULLY_NESTED_N_BOOTSTRAPS}")
    print(f"Full bootstrap: {cfg.N_BOOTSTRAPS}")
    print(("Selected      :" if selected else "Detected      :"), ", ".join(masters.keys()))
    print("=" * 96)

    run_main = run_mode in {"FULL_DATA", "BOTH"}
    run_nested = run_mode in {"NESTED_LOYO", "BOTH"}
    nested_root = Path(getattr(cfg, "NESTED_RESULTS_DIR", cfg.ROOT / "results_fully_nested"))
    if run_main:
        _run_all(masters, process_region, cfg.RESULTS_DIR, "FULL_DATA", audit_name)
        if selected:
            print("\nOverall (all-experiment) figures skipped because only some experiments were run. "
                  "When all are finished, run once without --experiments: completed experiments are "
                  "skipped and only the overall figures are made.")
        else:
            _overall_figures(masters)
    if run_nested:
        # Runs after FULL_DATA (and its figures), so those results are ready first.
        ensure_dir(nested_root)
        print(f"\nFully nested LOYO -> {nested_root}")
        _run_all(masters, process_region_fully_nested, nested_root, "NESTED_LOYO", audit_name)
        _write_low_folds_summary(nested_root, "Nested")
    print("\nAll detected experiments completed.")


def _overall_figures(masters):
    # Overall time-series figure: one row per experiment.
    if bool(getattr(cfg, "PLOT_INDEX_TIMESERIES", True)):
        try:
            import climate_index_timeseries as cit
            from stress_threshold_pipeline import feature_rule_hit, get_feature_unit
            out = cit.build_all_regions_from_saved(
                cfg.RESULTS_DIR, list(masters.keys()), rule_hit=feature_rule_hit, unit_fn=get_feature_unit,
                labels=getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {})
            if out is not None:
                print(f"Combined index time-series figure: {out}")
        except Exception as exc:
            print(f"WARNING combined index time-series figure failed: {exc!r}")

    # One-row figure with the 1:1 plots of every experiment in this run.
    if bool(getattr(cfg, "PLOT_RF_OBSERVED_VS_PREDICTED", True)):
        try:
            import rf_observed_vs_predicted as rop
            labels = getattr(cfg, "EXPERIMENT_DISPLAY_LABELS", {}) or {}
            out = rop.build_combined_from_saved(cfg.RESULTS_DIR, list(masters.keys()), labels=labels)
            if out is not None:
                print(f"Combined RF observed-vs-predicted figure: {out}")
        except Exception as exc:
            print(f"WARNING combined RF observed-vs-predicted figure failed: {exc!r}")

    # Overall versions of the per-experiment figures (existing PNGs assembled; no recomputation).
    if bool(getattr(cfg, "BUILD_OVERALL_FIGURES", True)):
        try:
            import overall_figures
            overall_figures.build_overall_figures(
                cfg.RESULTS_DIR, list(masters.keys()),
                overwrite=bool(getattr(cfg, "OVERWRITE_EXISTING_FIGURES", False)),
                rows=getattr(cfg, "OVERALL_FIGURE_ROWS", None))
        except Exception as exc:
            print(f"WARNING overall figures failed: {exc!r}")



if __name__ == "__main__":
    main()
