# Applying the framework to new data

## Quick start

Install the dependencies described in `README.md`. Run `python launch.py` in the extracted package directory, choose option 2, and follow the prompts. No Python source editing is necessary for the supported input layouts. The wizard previews the intended cases, years, number of spatial units, predictors and warnings. It will only write the workspace or start processing after you confirm the plan.

## Step-by-step: run your own dataset

**Step 1. Prepare the input.** Use one of the Excel templates or create your own annual master workbook. Keep `Year`, `Yield` and at least two unique climate predictors; more usable predictors may be needed after screening. Use one crop per project. For a pooled study, also provide `Province` (or your chosen subunit identifier) and `Harvested_Area`; for independent annual series, harvested area is optional. If several cases are combined in one file, include a grouping column such as `Country` or `Region`. Do not detrend or standardize the input yourself.

**Step 2. Save your data.** Save a new file in `input_data/` (e.g. `MyStudy.xlsx`) or in any other folder. Select that specific file, not the folder containing the supplied templates. For several input files, create a separate folder containing only your own case masters; leave the split column blank and use unique filename prefixes (e.g. `North_master.xlsx` and `South_master.xlsx`).

**Step 3. Start the wizard.** From the extracted package directory, after installing the dependencies, run:

```bash
python launch.py
```

Choose `2` (Apply the framework to new data). The following table follows the actual prompt order for a single workbook. `Enter` means press Enter without typing anything. The example uses P10/P90 and FULL_DATA; choose values suited to your study.

| Prompt | Pooled regional workbook | Independent multi-country workbook | One independent series |
|---|---|---|---|
| Input XLSX/CSV file or folder of masters | `input_data/MyRegions.xlsx` | `input_data/MyCountries.xlsx` | `input_data/MySeries.xlsx` |
| Crop name | Actual crop | Actual crop | Actual crop |
| Layout | `1` | `2` | `2` |
| Split into cases by column | `Region` | `Country` | Enter |
| Subunit identifier column | `Province` | `NONE` | `NONE` |
| Lower yield percentile | `10` | `10` | `10` |
| Upper yield percentile | `90` | `90` | `90` |
| Evaluation | `1` | `1` | `1` |
| Confirm units | `y` after checking units | `y` after checking units | `y` after checking units |
| Optional short case code (only for a single unsplit file) | Not asked | Not asked | `MyCase` (or Enter) |
| Predictor names separated by commas | List the climate columns, or Enter to discover | Same | Same |
| Optional predictor unit overrides | Supply if needed, or Enter | Same | Same |
| Optional aggregate | Enter if not needed | Enter if not needed | Enter |
| New output workspace path | `MyRegions_Results` | `MyCountries_Results` | `MySeries_Results` |
| Confirm plan | `2` to prepare and run | `2` | `2` |

Use the actual column names and input paths in your own file. For independent province-level analyses, use `Province` as the split column and `NONE` as the subunit. Layout `3` detects whether each declared case has multiple subunits, but does not choose the grouping column for you. The wizard asks for confirmation only after previewing cases, year coverage, features and warnings. Review this preview and cancel if anything is incorrect. Select `1` at the final prompt if you only want to prepare inputs without fitting models.

**Step 4. Inspect and validate.** FULL_DATA fits and evaluates rules on the available record; it is retrospective, not independent validation. Run fully nested LOYO as well when assessing reliability. You may choose `3` (BOTH) at the evaluation prompt, or use the prepared workspace later:

```bash
python custom_study.py --workspace MySeries_Results --stage pipeline --mode NESTED_LOYO
```

Use the workspace appropriate to your own study. The same action is available through `launch.py`, option `3`, then stage `2` (pipeline), mode `2` (NESTED_LOYO). LOYO and FULL_DATA results are saved separately.

**Step 5. Find the outputs.** The workspace contains `master_datasets/`, `study_manifest.json`, `requested_settings.json`, `results/<case>/` (FULL_DATA), and `results_fully_nested/<case>/` (nested LOYO), depending on the stages you ran. Choose a new workspace for changed inputs or scientific settings. No results are written to the article-reproduction folders by custom mode.

## Ready-to-edit Excel templates

Open `input_data/Template_Pooled_Analysis.xlsx` or `input_data/Template_Independent_Analysis.xlsx`. Both contain `Master_Data` (first sheet), `Units`, and `Instructions`. All sample values are synthetic. Replace all sample rows with your observed data, adapt predictor columns and the Units sheet, and save a new file. Select that particular file in the wizard; do not select the entire folder containing the two templates. To use folder mode, put only your actual case-specific input files in a separate folder.

| Wizard setting | Pooled template | Independent template |
|---|---|---|
| Layout | 1 (pooled) | 2 (independent) |
| Split into cases | Region | Country |
| Subunit identifier | Province | NONE |
| Harvested_Area | Required | Not required unless aggregation is requested |

Use the actual crop name, desired yield percentiles, evaluation mode, and a new output workspace. If you rename grouping or subunit columns, enter their new names at the corresponding prompts. The templates illustrate data structure, not model accuracy.

### Real-data example: Finland national potato yield

`input_data/FIN_Potato_national.xlsx` is a real-data example for independent analysis of national potato yield in Finland (1961–2022, 62 annual records, 24 climate predictors). It does not contain `Harvested_Area`, which is not required for this application. This example is separate from the WhF reproduction experiment (1999–2022). For new applications, use yield in t/ha and climate predictors in their original physical units. Data reuse is subject to the applicable source-data terms.

From the package root, check the example without fitting models:

```bash
python custom_study.py --spec examples/example_fin_potato_national.json --stage check
```

Run the independent example using P10/P90 and FULL_DATA in a new workspace:

```bash
python custom_study.py --spec examples/example_fin_potato_national.json --workspace FIN_Potato_Results --stage pipeline
```

Optionally run nested LOYO after the workspace exists (62 outer folds):

```bash
python custom_study.py --workspace FIN_Potato_Results --stage pipeline --mode NESTED_LOYO
```

Alternatively, run `python launch.py`, choose option 2, select `input_data/FIN_Potato_national.xlsx`, crop Potato, layout 2 (independent), no split column, subunit `NONE`, percentiles 10 and 90, evaluation 1 (FULL_DATA), confirm units after checking them, case code FIN, automatic predictors, no aggregate, and a new workspace. Choose prepare only or prepare and run at the final prompt. Select the single workbook, not the entire `input_data` folder. Constant predictors may be excluded by feature screening.

## Data layout

Use one crop per application. Supply one XLSX (sheet `Master_Data` or first sheet) or CSV, or a folder of XLSX/CSV masters. Each row represents one spatial unit in one calendar year. Data must already be prepared in the original physical units, not standardized or detrended. Do not submit previously processed Dataset A or B.

| Column | Meaning |
|---|---|
| `Year` | Integer year; consecutive annual records |
| `Yield` | Observed crop yield in t/ha |
| `Harvested_Area` | Positive harvested crop area in ha; required only for pooled cases and components of additional aggregates. Optional for independent series. |
| `Province` | Default subunit identifier (can represent any spatial unit). Optional for one annual series per case; filled from the case code if absent. |
| `Region`, `Country` | Optional grouping labels; explicitly select a split column when one file contains multiple cases. |
| `Crop` | Optional, must match the one requested crop. |
| `CDD_7`, `RX5day_5`, etc. | Numeric annual/monthly/phenological climate predictors; names need not be identical to the potato paper. |

For folder inputs use one file per experiment with a unique short case code before the first underscore (e.g. `North_master.xlsx` or `DE_master.csv`). Use letters, digits and hyphens for the code. A combined file can instead be divided into experiments by a selected column (`Country`, `Region`, `Province`, or another existing label); unsafe group names are assigned safe codes and retained in the manifest. Set the subunit identifier independently of the split column. For example, split by Country and use Province as the subunit to fit each country on its own province-year records. For already aggregated country-year series, split by Country and select NONE as subunit. If each case already has its own file, leave `split_by` empty.

## Layouts

- **pooled**: each base case must contain at least two subunits. Dataset A uses the provincial yield detrending and province-level standardization before pooling observations for RF. Dataset B aggregates the predictors and yields using annual harvested-area weights and detrends the aggregated yield. Yield classes and PV are derived from Dataset B. Subunits can represent provinces, districts, sites, etc., provided pooling and area weighting are scientifically appropriate.
- **single**: each base case must contain one unit with one observation per year. Dataset A uses the standardized annual series; Dataset B uses the unstandardized predictors and detrended yield of that same unit. If area is unavailable, the observed yield and predictors are used directly without weighting. No artificial area is generated; the prepared master omits the column, and area fields in internal data-layer outputs remain blank. If valid area is supplied, the weight cancels within each year. Different cases are analyzed independently. This layout can be used for independent countries, regions, provinces or sites.
- **auto**: detects the number of subunits separately for each base case, and chooses pooled or single-unit processing. It does not infer a desired administrative hierarchy or silently pool cases together. You must select the grouping/split column where needed and confirm the plan.

Optionally define named additional aggregate experiments from disjoint base cases, for example `WholeCountry=North,South`. The engine pools the original subunit-year rows before computing A and B; it does not average thresholds or regional means. Components must share the same annual record, non-overlapping subunit IDs, and complete positive observed harvested areas in ha. Base cases remain available as separate experiments. Nested aggregate definitions are not supported.

## Configuration and reproducibility

For automated use, create a JSON file such as the examples in `examples/`. Paths in `input` are relative to the specification file, or absolute. The `--workspace` path is relative to the terminal's current directory. Supported keys:

| Key | Description |
|---|---|
| `input` | File or folder path |
| `crop` | Crop name |
| `confirm_units` | Must be Boolean `true` after verifying consistent physical units |
| `layout` | `auto` (default), `pooled`, or `single` |
| `split_by` | Column name for splitting a single combined file; `null` otherwise |
| `unit_column` | Subunit identifier column, default `Province`; `null` for a single unit per case |
| `case_name` | Optional case code for a single unsplit file |
| `quantiles` | Lower and upper quantile fractions, default `[0.10, 0.90]` |
| `mode` | `FULL_DATA`, `NESTED_LOYO`, or `BOTH` (default) |
| `feature_columns` | Explicit shared list of predictors; recommended. If omitted, numeric candidates are detected, excluding known identifier/response/audit columns. Review carefully to avoid including numeric metadata. |
| `exclude_columns` | Optional additional non-predictor columns |
| `feature_units` | Optional mapping of predictor names to physical units, e.g. `{"CDD_7":"day","RX5day_5":"mm"}` |
| `nonnegative_features` | Optional list of additional predictors with a nonnegative physical domain |
| `aggregate_groups` | Optional map of aggregate case codes to lists of base case codes |

For the supplied format demonstration:

```bash
python custom_study.py --spec examples/example_auto.json --stage check
python custom_study.py --spec examples/example_auto.json --workspace demo_auto --stage prepare
python custom_study.py --workspace demo_auto --stage pipeline --mode FULL_DATA
```

To prepare and run directly, use a new workspace:

```bash
python custom_study.py --spec examples/example_independent_and_aggregate.json --workspace demo_independent --stage pipeline --mode BOTH
```

Once processing has succeeded, use the relevant diagnostics:

```bash
python custom_study.py --workspace demo_independent --stage threshold-checks
python custom_study.py --workspace demo_independent --stage validation
python custom_study.py --workspace demo_independent --stage exceedance
```

The validation stage requires both FULL_DATA and nested LOYO outputs; exceedance requires LOYO outputs. An individual case can be run with `--experiments CASE1 CASE2` at the pipeline stage. For a new set of inputs/settings, create a fresh workspace. Custom mode saves normalized masters, a manifest with chosen case definitions and input hashes, and the original requested settings. Changed snapshots are rejected, and automatic reuse of old model fits/folds is disabled. Results go to that workspace, not the paper folders. Reproduction mode uses the original paper profiles and paths. Keep only the data and settings used for a particular run when archiving it.

## Data checks and limitations

The preflight rejects duplicate spatial-unit/year keys, gaps, unmatched periods within pooled cases, missing or nonfinite predictor/yield values, missing/invalid areas for pooled or aggregate cases, negative yield, overlapping aggregate components, insufficient predictor variation, incompatible layouts, and incompatible declared units. It requires a minimum of 10 consecutive years per case as a conservative software guard and warns below 20 years. This minimum does not guarantee statistically reliable estimates. Independent experiments may cover different continuous periods. Select the same feature columns across cases in one workspace; use separate workspaces when predictor sets or crop definitions differ. The code does not perform historical imputation or choose climate windows for you. Numeric predictors with unknown units are flagged; verify that the original operational grid (0.5 units by default, 1 mm for precipitation) is appropriate. Fine-scale predictors may require explicitly documented rescaling or methodological adaptation; arbitrary threshold increments are not automatically calibrated. For independent cases not used in aggregates, absent or invalid area is omitted with a warning and recorded in the manifest. The preflight does not certify the physical meaning or measurement quality of the data.

The paper's SSA detrending, RF, SHAP, OFS, PDP, margin-constrained threshold selection and voting workflow is retained. For new single-unit cases with a short series, the inner year-grouped CV count is capped at floor(training years / 2) to prevent undefined R² from single-observation validation folds. That safeguard is custom-only. Yield percentiles are applied to the full record or fold-specific training record as appropriate to the existing evaluation. The held-out reference class remains defined on the full observed record. As in the paper, the resulting rules are diagnostic screening thresholds, not deterministic farm-level decisions. In a new application, the engine can still reject poor fits or insufficient usable predictors after screening. The synthetic examples demonstrate input handling; they are not evidence of model skill. See Section 7 of `README.md` for the testing scope.
