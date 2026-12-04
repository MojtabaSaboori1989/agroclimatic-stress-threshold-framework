# Exploratory LOYO threshold-exceedance analysis (Figure A16)

`loyo_exceedance_severity.py` is a post-processing script. It does not fit RF models, reselect features, recalibrate thresholds or change LOYO classifications. Use the saved results from the fully nested, held-out-excluded SSA runs. The script works with the Finnish and Dutch experiments together or separately.

## Run with saved nested results (recommended)

From the package directory, after all nine experiments have completed fully nested LOYO:

```bash
python run_study.py --country both --stage exceedance
```

This reads both country-specific result folders and writes the combined Figure A16 and workbook to `combined_results/exceedance_diagnostics/`. To run just one country, use `--country Finland` or `--country Netherlands`.

The underlying script can also be called directly with explicit paths:

```bash
python loyo_exceedance_severity.py --nested countries/Finland/results_fully_nested countries/Netherlands/results_fully_nested --master-dir countries/Finland/master_datasets countries/Netherlands/master_datasets --out combined_results/exceedance_diagnostics
```

If only summary files and master workbooks are available:

```bash
python loyo_exceedance_severity.py --summary countries/Finland/results_fully_nested/nested_low_folds_summary.xlsx countries/Netherlands/results_fully_nested/nested_low_folds_summary.xlsx --master-dir countries/Finland/master_datasets countries/Netherlands/master_datasets --out combined_results/exceedance_diagnostics
```

The preferred source is `results_fully_nested/<experiment>/03_evaluation/FULLY_NESTED_LOYO_validation.xlsx` (sheets `Year-by-Year LOYO`, `Fold Thresholds`) and `results_fully_nested/<experiment>/01_data/DatasetB_regional_weighted_and_yield_classes.xlsx`. If Dataset B is absent, annual indicators are reconstructed from the original regional masters. The summary fallback uses the `All folds` sheet, the saved hit list and textual fold STa rules. Exact validation workbooks are preferred. National experiments pool province-year masters and weight by harvested area. Master workbooks must cover precisely the same years as the LOYO output. Direct invocation without arguments uses the selected country profile (environment variable `PAPER2_COUNTRY`, default Netherlands).

## Definition

For each recorded hit, let x be the unrounded held-out regional indicator value and t its directional fold STa. The magnitude is max(0, x − t) for an upper-side rule or max(0, t − x) for a lower-side rule, divided by the sample SD (ddof=1) of the corresponding **unrounded regional** indicator over the training years only. The held-out year is excluded from that SD. The script reproduces the original operational half-step rounding and checks the recorded hit list for every fold; two-sided rules count only once. If a rounded hit lies slightly outside the raw threshold, its raw exceedance is zero. A boundary hit in a constant series is assigned zero; a positive exceedance with zero SD raises an error. For cases with no hits, the maximum is zero. The primary metric is the maximum over the recorded hits, not an average of the hit magnitudes. `--rounded-exceedance` instead uses the operational-grid distance, and `--ddof 0` uses the population SD for sensitivity checks. Use `--unrounded-votes` only if the original pipeline was explicitly run with `ROUND_FEATURE_VALUES_FOR_STA=False`.

Panel (a) displays all valid experiment-year cases. Panel (b) excludes zero-hit cases and compares missed Low cases with correctly classified Non-low cases. The AUC uses the maximum standardized exceedance as the score and Low as the positive class. It is an exploratory descriptive measure, not the validation score of a new prediction model. No independence-based p-values are reported. Panel (b) uses horizontal jitter solely to separate points; bars indicate medians. Panel (a) uses the exact vote shares. Additional checks include zero-hit cases, one-vote-short cases, regional-only cases and a pair-weighted AUC computed within identical stress-hit counts. That last statistic may differ from other ways of adjusting for vote count.

## Outputs

All files are written to `exceedance_diagnostics` (or `--out`):

- `loyo_exceedance_severity.xlsx`: Folds, Crossed indicators, AUC sensitivity, Settings.
- `loyo_exceedance_severity.png`: two-panel figure at 600 dpi.
- `loyo_exceedance_severity.pdf`: vector figure.

The script stops on missing/duplicate folds, inconsistent voting or a mismatch between recomputed and recorded operational hits. It assumes the original AT_LEAST_HALF voting rule for the plotted boundary. Check the settings and sample sizes before reporting manuscript numbers. The complete paper requires 241 cases from all nine experiments. Do not treat the Dutch-only results as the combined results.

## Dependencies

The existing pipeline requirements already include numpy, pandas, matplotlib, scikit-learn and openpyxl.
