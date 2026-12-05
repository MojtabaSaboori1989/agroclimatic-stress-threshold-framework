# A transferable framework for detecting agroclimatic stress thresholds and types linked to crop-yield loss

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24857107.svg)](https://doi.org/10.5281/zenodo.24857107)

**Archived software (v4.4):** [Zenodo](https://doi.org/10.5281/zenodo.24857107). Please cite this version when reproducing the associated study. See [CITATION.cff](CITATION.cff) for citation metadata.

Companion processing code for **A transferable framework for detecting agroclimatic stress thresholds and types linked to crop-yield loss: a potato case study in Finland and the Netherlands** (European Journal of Agronomy, revised manuscript EURAGR20680R1).

This package has one shared scientific engine, fixed paper-reproduction profiles and a guided new-application mode for independent or pooled spatial units. It supports the observed-yield Finland and Netherlands case studies, FULL_DATA threshold discovery and retrospective evaluation, fully nested leave-one-year-out (LOYO) evaluation, RF threshold comparison, and supplementary reporting. The package implements the main SSA-based workflow and fully nested LOYO evaluation.


## 1. Installation

Use a clean Python environment. In a terminal, change into the extracted package directory:

```bash
python -m venv .venv
```

Activate it (Windows PowerShell: `.venv\Scripts\Activate.ps1`; Linux/macOS: `source .venv/bin/activate`), then:

```bash
python -m pip install -r requirements.txt
```

The SSA implementation requires `pyts`. No substitute detrending is used. To record your computational environment after installation and a successful run, use `python -m pip freeze > requirements-lock.txt`. Full RF/SHAP/bootstrap runs can be computationally expensive.

## 2. Input workbooks and country profiles

| Country | Regional experiments | Automatically generated national experiment | Observed period | Lower / upper yield percentiles |
|---|---|---|---|---|
| Finland | NF, CF, SF | WhF | 1999–2022 | 10th / 90th |
| Netherlands | NNL, WNL, ENL, SNL | WhNL | 1994–2022 | 11th / 89th |

Place the regional workbooks in the corresponding country folders. Keep one workbook per regional experiment; the code generates national workbooks by pooling the province-year records. Do not manually place WhF or WhNL in the regional master folders.

```text
countries/
  Finland/
    master_datasets/
      NF_province_year_master.xlsx
      CF_province_year_master.xlsx
      SF_province_year_master.xlsx
  Netherlands/
    master_datasets/
      NNL_province_year_master.xlsx
      WNL_province_year_master.xlsx
      ENL_province_year_master.xlsx
      SNL_province_year_master.xlsx
```

The repository includes all seven regional study masters: 384 Finnish and 348 Dutch province-year records. It also includes synthetic input templates and a separate real-data example of national potato yield in Finland (Section 5).

For reproduction mode and pooled custom cases, each workbook must contain a `Master_Data` sheet (or the master data as its first sheet), `Province`, `Year`, `Yield` (t/ha), `Harvested_Area` (ha), and numeric climate predictors. `Region` is an optional spatial label. Preserve province names and complete observed-year records. The engine does not guess or convert units. Regional indicators and yields use harvested-area weighting. The national analysis uses pooled province-year data, not an unweighted mean of regional series.

The optional `00_build_province_year_master.py` merges prepared climate-feature and wide-format yield/harvested-area workbooks. It does not retrieve the original raw data or calculate daily climate indices. Set `REGION_FILES` inside that script and put the corresponding source workbooks under `countries/<country>/source_data/`. Select the country via `PAPER2_COUNTRY` as described in Section 6. Skip this step if the masters already exist. Raw daily climate and agricultural source files are not included.

## 3. Run the study

For a guided menu, run `python launch.py` and select **1. Reproduce the article**. The non-interactive reproduction entry point is `run_study.py`. It starts each country's analysis in a separate Python process, keeping configuration, parallel workers and saved results isolated. Check the inputs first:

```bash
python run_study.py --country both --stage check
```

For both countries (all nine experiments, both evaluation modes):

```bash
python run_study.py --country both --mode BOTH
```

To run individual countries or stages:

```bash
python run_study.py --country Finland --mode BOTH
python run_study.py --country Netherlands --mode BOTH
python run_study.py --country both --mode FULL_DATA
python run_study.py --country both --mode NESTED_LOYO
```

To limit execution to selected experiments (all regional inputs for the selected country must still be present):

```bash
python run_study.py --country Finland --mode BOTH --experiments NF WhF
python run_study.py --country Netherlands --mode NESTED_LOYO --experiments NNL
```

`country_profiles.py` selects the paper-specific observed periods, regional groups and yield-class quantiles. `config.py` holds shared scientific settings (SSA window fraction 0.45, random seed 42, RF grid, odd-first feature-subset search, bootstrap counts, operational threshold grid, and at-least-half majority voting). Worker counts can be adjusted to the available CPU and memory. Scientific settings should not be changed when reproducing the paper. Completed experiments and folds may be reused: use empty result folders for a fresh reproduction or when input data or settings change.

### Feature-subset search and early stopping

For each FULL_DATA experiment and each fully nested LOYO fold, the engine first evaluates the available SHAP Top-5, Top-7 and Top-9 candidates. If a valid candidate has non-negative OOB R², OFS selection uses the existing RMSE/R² and SHAP-plateau rule within that tier and no smaller or even-sized subsets are fitted for reporting. If all tested odd candidates have negative OOB R², the engine proceeds to Top-4, Top-6 and Top-8, and then to Top-2 and Top-3 only when required. Tiers with no available candidate are skipped. The default `FIT_ALL_SUBSET_KS_FOR_REPORTING = False` avoids extra fits after selection. Audit rows for skipped candidates retain blank OOB metrics and `NOT_TESTED_AFTER_OFS_SELECTION`; unavailable candidates are identified separately. `Available` means sufficient predictors exist, whereas `Tested` means that the subset was fitted. To reproduce the feature-subset performance curves in Figure 3 of the article (k = 4–9), set `FIT_ALL_SUBSET_KS_FOR_REPORTING = True` in `config.py` and run FULL_DATA with fresh result folders. This evaluates additional subsets for reporting without changing the OFS selection rule. Leave the switch at `False` for routine applications.

### Processing sequence

1. Read and audit province-year master data; generate the national aggregate master.
2. Construct pooled province-level Dataset A and harvested-area-weighted Dataset B, with SSA detrending and yield-class definitions.
3. Spearman screening, RF tuning, SHAP ranking, optimal cumulative feature-subset selection.
4. PDP-derived initial stress thresholds (STi), bootstrap uncertainty margins, margin-constrained operational thresholds (STa).
5. FULL_DATA evaluation using stress-hit majority voting.
6. Fully nested LOYO: exclude each held-out year; re-estimate detrending, training labels/PV, feature selection, RF and thresholds. The held-out reference class remains the full-record observed class.

## 4. Outputs and combined reporting

Each country's folders are independent:

| Folder (under `countries/<country>/`) | Content |
|---|---|
| `generated_aggregate_masters/` | Automatically constructed national master |
| `results/<experiment>/` | FULL_DATA data layers, feature selection, thresholds, evaluation and plots |
| `results_fully_nested/<experiment>/` | Fold-specific output and nested evaluation |
| `results_fully_nested/nested_low_folds_summary.xlsx` | Saved fold votes, thresholds, missed Low cases and stability diagnostics |

After both main stages complete, run the supplemental diagnostics and combined validation comparison:

```bash
python run_study.py --country both --stage threshold-checks
python run_study.py --country both --stage validation
python run_study.py --country both --stage exceedance
```

`threshold-checks` performs RF-derived threshold and unconstrained skill checks for each country separately. `validation` combines the saved FULL_DATA and fully nested LOYO evaluation files, without fitting a pooled cross-country model. `exceedance` produces the exploratory Figure A16 from saved fully nested LOYO files; it does not change the fitted rules. Both combined reporting stages require saved result files for all nine experiments. The combined outputs are written to `combined_results/`, including `validation_levels_comparison.xlsx` and `exceedance_diagnostics/loyo_exceedance_severity.png`, `.pdf` and `.xlsx`. For a single-country report, use `--country Finland` or `--country Netherlands`; outputs go to that country's `reporting/` folder. See `README_exceedance.md` for exact definitions and fallback input formats. The complete figure should cover 241 experiment-year cases (4 × 24 Finnish + 5 × 29 Dutch). Check the sample counts and numeric results before citing them.

Additional reporting utilities include `make_overall_figures.py`, `make_obs_pred_figure.py`, `make_index_timeseries_figure.py`, `make_density_plots.py`, `make_main_pdp_figure.py`, `make_threshold_checks_figure.py` and `check_loyo_detrending_leakage.py`. These can be used after selecting the country (Section 6). Use `python <script>.py --help` for arguments and output locations.

## 5. Transfer to other regions or crops

Use the same framework for your own data without editing Python source files. Follow the steps below from the extracted package directory.

1. Install the dependencies (Section 1).
2. Open `input_data/Template_Pooled_Analysis.xlsx` for pooled subunits or `input_data/Template_Independent_Analysis.xlsx` for independent annual series. Replace **all** synthetic rows in `Master_Data` with your own observed data. Adapt the climate-predictor columns and update `Units`. Alternatively, prepare your own XLSX or CSV using the same structure.
3. Save your data as a new file, for example `input_data/MyStudy.xlsx`, or anywhere on your computer. Supply annual yield in t/ha, consecutive years, and numeric climate predictors in their original units. `Harvested_Area` in ha is required for pooling, but optional for independent annual series. Supply one crop per application and at least 10 consecutive years per case (20 or more are recommended; this does not guarantee reliable estimates).
4. Run:

```bash
python launch.py
```

5. Select **2. Apply the framework to new data**. Enter the path to your actual XLSX/CSV file. For multiple separate case files, use a dedicated folder containing only those files, not the entire `input_data` folder.
6. Select the layout and grouping using the table below. Confirm the units, choose yield-class percentiles and an evaluation mode, select the predictors, and review the plan before execution.
7. Enter a new output workspace path (e.g. `MyStudy_Results`). At the final prompt choose **1** to prepare only or **2** to prepare and run. The code creates the normalized masters and both internal data layers; no manual detrending or standardization is needed.

| Application | Layout | Split column (one combined file) | Subunit identifier | Harvested_Area |
|---|---|---|---|---|
| Several provinces pooled within each region | 1 | Region | Province | Required |
| Independent countries in one file | 2 | Country | NONE | Optional |
| Independent provinces in one file | 2 | Province | NONE | Optional |
| One independent annual series | 2 | Enter (no split) | NONE | Optional |
| Mixed pooled and independent cases | 3 | Relevant grouping column, if needed | Actual subunit column | Required for pooled cases |

For folder mode, leave the split column empty and name files with distinct case prefixes, e.g. `DE_master.xlsx` and `FR_master.xlsx`. Confirm the correct spatial grouping: automatic layout detection does not infer a desired administrative hierarchy. Additional aggregate experiments require positive harvested areas, disjoint subunits and matching year coverage.

Choose evaluation **1 (FULL_DATA)** for retrospective discovery and evaluation, **2 (NESTED_LOYO)** for fully nested year-wise validation, or **3 (BOTH)** for both. Start with FULL_DATA to inspect results; use nested LOYO to assess year-wise diagnostic reliability. Review automatically discovered numeric predictors and explicitly select climate indicators if your file contains numeric metadata.

Results are saved in the selected workspace: `master_datasets/` contains the normalized inputs, `results/` contains FULL_DATA results, and `results_fully_nested/` contains nested LOYO results when run. Use `launch.py` option **3** to reopen a prepared workspace, or run:

```bash
python custom_study.py --workspace MyStudy_Results --stage pipeline --mode NESTED_LOYO
```

See [CUSTOM_APPLICATIONS.md](CUSTOM_APPLICATIONS.md) for a complete prompt-by-prompt guide, input schema, layout definitions, JSON-based execution and output details. Prepare climate windows and indicator definitions appropriate to the new crop and location. The resulting thresholds require local calibration and validation; they are not universal physiological or field-level limits.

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

## 6. Direct use of existing individual scripts

The recommended entry point is `run_study.py`; it sets the country automatically. Existing scripts that import `config.py` read the `PAPER2_COUNTRY` environment variable. Direct use defaults to the Netherlands profile. To use the Finnish profile directly in Windows PowerShell:

```powershell
$env:PAPER2_COUNTRY = 'Finland'
python make_overall_figures.py
python make_threshold_checks.py
```

In Windows CMD use `set PAPER2_COUNTRY=Finland`; in Linux/macOS use `export PAPER2_COUNTRY=Finland`. Set the variable to `Netherlands` for Dutch runs. For direct comparison and exceedance utilities, pass explicit input/output paths if combining countries. Use only fully nested LOYO results for the revised manuscript.

## 7. Scope and reproducibility

This repository implements the SSA-based agroclimatic stress-threshold detection framework, the observed-yield case studies in Finland and the Netherlands, fully nested leave-one-year-out (LOYO) evaluation, and supplementary threshold and classification diagnostics.

The workflow starts from prepared annual master datasets. Raw daily climate processing and sensitivity experiments using alternative yield-detrending methods are outside its scope.

The required Python packages are listed in `requirements.txt`. Users can record their computational environment using `python -m pip freeze > requirements-lock.txt`.

The framework also supports applications to other crops, geographical regions, climate indicators, and temporal records through the provided input templates and configurable analysis settings.
