from pathlib import Path
from country_profiles import COUNTRY_PROFILES, country_root, selected_country, CUSTOM_PLAN

COUNTRY = selected_country()
PROFILE = COUNTRY_PROFILES[COUNTRY]
ROOT = country_root(COUNTRY)
MASTER_DIR = ROOT / "master_datasets"
RESULTS_DIR = ROOT / "results"
# Any .xlsx file in master_datasets can be used. The case/region code is the
# text BEFORE the first underscore in the filename:
#   R1_input.xlsx -> R1
#   COUNTRY_master.xlsx -> COUNTRY
# Keep only one master workbook per case prefix.
MASTER_GLOB = "*.xlsx"

# Optional aggregate experiments assembled from existing case masters.
# This is fully generic: keys are output experiment codes and values are component
# case codes. Leave empty for ordinary independent cases.
# Example:
# AGGREGATE_EXPERIMENT_GROUPS = {
#     "WholeCountry": ["North", "Central", "South"],
# }
AGGREGATE_EXPERIMENT_GROUPS = {PROFILE["aggregate"]: list(PROFILE["regions"])} if PROFILE["aggregate"] else {}
BUILD_AGGREGATE_EXPERIMENTS = True

# Optional short display label used in figures. By default the experiment code
# itself is used, e.g. R1 or COUNTRY.
EXPERIMENT_DISPLAY_LABELS = {}

# -----------------------------------------------------------------------------
# Master-input units (public data contract)
# -----------------------------------------------------------------------------
# The shareable pipeline intentionally does NOT guess or convert these units.
# Every master workbook must already contain:
#   Year
#   Yield            : tonnes per hectare (t/ha)
#   Harvested_Area   : hectares (ha), required for pooled/aggregate cases
# Independent custom series may omit area; no synthetic weights are created.
# Region and Province are optional labels; when absent they are filled from the
# filename case prefix.
# This fixed contract prevents source-specific units (e.g. kg/ha or 1000 ha)
# from being mixed silently across case studies.
YIELD_ANALYSIS_UNIT = "t/ha"
HARVESTED_AREA_ANALYSIS_UNIT = "ha"
STRICT_MASTER_UNIT_CONTRACT = True

# Backward-compatible alias used for the yield-axis label.
YIELD_UNIT = YIELD_ANALYSIS_UNIT

# Optional exact unit overrides for custom predictors. Built-in inference covers
# common indicators (RX1day/RX5day -> mm; CDD/CWD/CFD/CCD/CSU -> day;
# temperature variables -> degC). Example: {"VPD_7": "kPa"}.
FEATURE_UNIT_OVERRIDES = {}
# Optional extra predictors that are physically constrained to x >= 0 but whose
# names/units are not recognized automatically.
NONNEGATIVE_FEATURES = ()

# Feature discovery is generic. If FEATURE_COLUMNS is None, all numeric columns
# in the master except ID/response/audit columns are treated as predictors.
# Set FEATURE_COLUMNS explicitly for maximum control in a new application.
FEATURE_COLUMNS = None
EXTRA_NON_FEATURE_COLUMNS = ()

# -----------------------------------------------------------------------------
# Run mode
# -----------------------------------------------------------------------------
# User-selectable workflow:
#   "FULL_DATA"  : full-data discovery, thresholds (STi/M/STa) and full-data evaluation
#   "NESTED_LOYO": fully nested year-by-year LOYO only. For every held-out year the
#                  whole chain is repeated on training years only: lower/upper yield percentiles and PV,
#                  Spearman filtering, standardization, RF tuning, SHAP ranking,
#                  k selection, PDP/STi/M and STa (current rules). The observed class
#                  of the held-out year stays the full-data class. SSA detrending is
#                  also refit in every fold with the held-out year excluded (its yield
#                  and harvested area interpolated from the neighbouring years; dropped
#                  when it is the first/last year), so nothing from the held-out year
#                  enters the training labels, PV or RF target.
#   "BOTH"       : FULL_DATA for all experiments (-> RESULTS_DIR), then fully nested
#                  LOYO for all experiments (-> NESTED_RESULTS_DIR)
# (The earlier fixed-signature LOYO has been removed.)
# The mode can also be given on the command line, which overrides RUN_MODE:
#   python run_pipeline.py --mode NESTED_LOYO
RUN_MODE = "BOTH"
# Run only some experiments (None = all detected). Usually given on the command line
# instead, so several cmd windows can run different experiments at the same time:
#   python run_pipeline.py --experiments NF        (aggregates: --experiments WhF WhNL)
EXPERIMENTS = None
VALID_RUN_MODES = ("FULL_DATA", "NESTED_LOYO", "BOTH")
NESTED_RESULTS_DIR = ROOT / "results_fully_nested"

# -----------------------------------------------------------------------------
# Deterministic row order / CV
# -----------------------------------------------------------------------------
# Dataset A is canonicalized by normalized Province + Year before RF/SHAP.
# GridSearchCV is grouped by Year, so shuffling the input workbook cannot define
# folds or change the seeded RF row mapping.
CANONICAL_MODEL_ROW_ORDER = ("Province", "Year")
GROUP_CV_BY_YEAR = True

# -----------------------------------------------------------------------------
# Master-only preprocessing
# -----------------------------------------------------------------------------
SSA_WINDOW_FRACTION = 0.45
SSA_TREND_COMPONENTS = (0,)
# Paper-specific observed-yield class definitions (Finland P10/P90; Netherlands P11/P89).
LOWER_YIELD_QUANTILE, UPPER_YIELD_QUANTILE = PROFILE["quantiles"]
# -----------------------------------------------------------------------------
# Spearman filtering
# -----------------------------------------------------------------------------
COLLINEARITY_ABS_RHO = 0.70
MIN_SPEARMAN_PERIODS = 8
LINKAGE_METHOD = "complete"

# -----------------------------------------------------------------------------
# Random forest / SHAP
# -----------------------------------------------------------------------------
RANDOM_STATE = 42
INNER_CV = 10
RF_N_JOBS = -1
# Restored to the grid stated in the Paper-2 method/manual workflow.
RF_PARAM_GRID = {
    "n_estimators": [50, 100, 150],
    "max_depth": [5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

# -----------------------------------------------------------------------------
# Feature-set selection v18
# -----------------------------------------------------------------------------
# Cumulative SHAP Top-k signatures are tested in an odd-first search to reduce
# exact 50% voting ties when predictive performance permits it.
PRIMARY_FEATURE_K_MIN = 2
PRIMARY_FEATURE_K_MAX = 9
ODD_PRIMARY_FEATURE_KS = (5, 7, 9)
EVEN_FALLBACK_FEATURE_KS = (4, 6, 8)
SMALL_FALLBACK_FEATURE_KS = (2, 3)

# Keep audit rows for k=2..9, but do not fit additional subsets after OFS selection.
# Skipped candidates have blank metrics and an explicit not-tested status.
# Set this optional switch to True only for an exhaustive reporting-only audit.
EXPORT_ALL_SUBSET_KS = tuple(range(2, 10))
FIT_ALL_SUBSET_KS_FOR_REPORTING = False

# Tier logic is unchanged from v17:
#   Tier 1: 5,7,9
#   Tier 2: 4,6,8 only if every tested Tier-1 OOB R² is < 0
#   Tier 3: 2,3 only if every tested Tier-2 OOB R² is < 0
# Within the active tier, v18 first defines a practical-equivalence set:
#   RMSE no more than 1% above the best RMSE, AND
#   R² no more than 0.01 below the best R².
# If several k values are equivalent, the smaller k is the starting point, but
# the cutoff is extended to a larger equivalent odd k when all intervening SHAP
# ranks belong to the same uncertainty-overlap plateau.
FEATURE_SELECTION_RMSE_REL_TOL = 0.01
FEATURE_SELECTION_R2_ABS_TOL = 0.01
SHAP_IMPORTANCE_BOOTSTRAPS = 500
SHAP_IMPORTANCE_CI = 0.95
FEATURE_SELECTION_METHOD = "V18_PRACTICAL_EQUIVALENCE_PLUS_SHAP_PLATEAU"
# Pareto is retained only as an audit. Equal-weight Utopia is used only as a
# visible fallback if RMSE/R² tolerances produce no common eligible candidate.
KEEP_FEATURE_SELECTION_PARETO_AUDIT = True


# -----------------------------------------------------------------------------
# Fully nested LOYO (RUN_MODE = "BOTH" or "BOTH")
# -----------------------------------------------------------------------------
# Majority-voting denominator in each fold = the fold-selected k, even if a fold
# cannot derive a threshold for one of its features (missing rule = zero vote).
LOYO_FIXED_VOTING_DENOMINATOR = True
FULLY_NESTED_OUTER_N_JOBS = 4         # held-out years run in parallel
FULLY_NESTED_RF_N_JOBS = 3            # RF workers inside each fold
FULLY_NESTED_BOOTSTRAP_N_JOBS = 1
FULLY_NESTED_N_BOOTSTRAPS = 100
SKIP_COMPLETED_FOLDS = True           # reuse finished fold_result.xlsx files
# After the nested stage, write <NESTED_RESULTS_DIR>/nested_low_folds_summary.xlsx
# (fold features + STa, votes, distance to STa for Low years, feature frequency;
# compared with FULL_DATA when RESULTS_DIR has FULL_DATA results). Reporting only.
BUILD_NESTED_LOW_FOLDS_SUMMARY = True
FULLY_NESTED_RECLASSIFY_YIELD_EACH_FOLD = True   # training-only lower/upper yield percentiles and PV inside folds
FULLY_NESTED_FIXED_FULLDATA_TRUTH = True         # held-out truth = full-data class

# -----------------------------------------------------------------------------
# PDP / STi / bootstrap
# -----------------------------------------------------------------------------
PDP_GRID_RESOLUTION = 100
N_BOOTSTRAPS = 100
BOOTSTRAP_N_JOBS = -1
MIN_VALID_BOOTSTRAP_CROSSINGS = 5
MIN_ALIGNED_BOOTSTRAP_CROSSINGS = 5
PV_RESCUE_STEP = 0.05
PV_RESCUE_MAX_FRACTION_TOWARD_LOW = 0.50
ALLOW_INTERIOR_CROSSING_DENSITY_FALLBACK = True
# If the PDP supports both outer tails, allow the operational layer to compare
# lower-only, upper-only, and lower-OR-upper.  BOTH is not forced; it survives
# only when it improves the Low/Normal/High class-balanced criterion.
ALLOW_TWO_SIDED_OPERATIONAL_RULE = True
# Backward-compatible alias retained for older scripts.
RETAIN_BOTH_VALID_OUTER_TAIL_DIRECTIONS = ALLOW_TWO_SIDED_OPERATIONAL_RULE
ROUND_FEATURE_VALUES_FOR_STA = True
CROSSING_METHOD = "PAPER3_F1_MULTI_CROSSING_DIRECTIONAL"

# -----------------------------------------------------------------------------
# v18 operational STa selection
# -----------------------------------------------------------------------------
# STi and its bootstrap directional interval still come from the PDP engine.
# STa selection itself no longer uses the legacy 4:2:3 score.
# Every allowed operational rule is evaluated directly on Low/Normal/High:
#   Low correctness    = stress hit rate in Low
#   Normal correctness = non-stress rate in Normal
#   High correctness   = non-stress rate in High
# Candidate rules should, where possible, detect at least half of Low years.
# Among those candidates, maximize the equal-class-weight mean correctness.
MIN_LOW_SUPPORT_FRACTION = 0.50
STA_SELECTION_METHOD = "MIN_LOW_SUPPORT_THEN_MAX_CLASS_BALANCED_ALIGNMENT"
KEEP_STA_PARETO_AUDIT = True

# -----------------------------------------------------------------------------
# Voting / TFY
# -----------------------------------------------------------------------------
# Historical operational rule retained: an exact 50% vote predicts Low.
VOTING_RULE = "AT_LEAST_HALF"
# TFY = Tie-Effect Year: exact k/2 stress hits for an even voting denominator.
REPORT_TFY_FOR_EVEN_K = True

# -----------------------------------------------------------------------------
# Runtime / outputs
# -----------------------------------------------------------------------------
# True: if a case's results already exist (RUN_MODE-specific completion files),
# the analysis is NOT repeated; only missing figures (e.g. the index time series)
# are built from the saved files. Set False to force a complete re-run.
SKIP_COMPLETED_REGIONS = True
# With SKIP_COMPLETED_REGIONS, existing figures are kept unless this is True.
OVERWRITE_EXISTING_FIGURES = False
FIGURE_DPI = 300
SHOW_FIGURES = False
SAVE_RF_MODEL = False
SAVE_PDP_PICKLES = False

# -----------------------------------------------------------------------------
# Climate-index time-series figure (reviewer request; plotting only)
# -----------------------------------------------------------------------------
# Writes results/<CASE>/05_index_timeseries/<CASE>_selected_index_timeseries.png:
# one panel per selected indicator, province series (grey), area-weighted
# regional series, yield-class markers, STa line(s) and stress zone.
PLOT_INDEX_TIMESERIES = True
INDEX_TIMESERIES_SHOW_PROVINCES = True
# None = all panels in ONE row; an integer wraps panels onto several rows.
INDEX_TIMESERIES_NCOLS = None
INDEX_TIMESERIES_PANEL_WIDTH = 2.9   # inches per panel
INDEX_TIMESERIES_PANEL_HEIGHT = 2.6
# Vertical gap (inches) between the panels and the title / legend.
INDEX_TIMESERIES_TITLE_LEGEND_GAP = 0.08
# Write the two-digit year next to each Low-yield (Sh) year, e.g. 18 = 2018.
INDEX_TIMESERIES_LABEL_LOW_YEARS = True
# Compact manuscript figure (make_index_timeseries_figure.py --example NF NNL):
# number of top SHAP-ranked selected indicators shown per experiment.
INDEX_TIMESERIES_EXAMPLE_TOP_N = 3

# -----------------------------------------------------------------------------
# RF observed vs OOB-predicted yield, 1:1 plot (reviewer request; plotting only)
# -----------------------------------------------------------------------------
# Writes results/<CASE>/06_rf_observed_vs_predicted/: the 1:1 figure and a workbook
# with province-year observed / OOB-predicted detrended yield (t/ha) + statistics.
# For already completed cases the selected RF is refitted from the saved
# hyper-parameters (seconds; OOB R² is checked against the saved value).
PLOT_RF_OBSERVED_VS_PREDICTED = True
# Points are province-years (Dataset A); yield classes belong to the regional
# series (Dataset B), so points are not coloured by class unless set True.
RF_OBS_PRED_COLOR_BY_CLASS = False
# After all experiments, results/RF_observed_vs_predicted_all.png shows every
# experiment side by side in one row. True = identical axis range in all panels.
RF_OBS_PRED_SHARED_LIMITS = False

# -----------------------------------------------------------------------------
# Overall figures (all experiments in one figure; plotting only)
# -----------------------------------------------------------------------------
# After all experiments, results/overall_figures/ gets an all-experiment version of
# each per-experiment figure (yield classes, Spearman heatmap, feature-set selection,
# SHAP ranking, PDP thresholds, class densities, confusion matrices). The saved
# PNGs are assembled as they are. Single-panel figures: all experiments in one row;
# PDP / density figures: one centred row per experiment.
BUILD_OVERALL_FIGURES = True
# Optional grouping of single-panel figures into centred rows, e.g.
# OVERALL_FIGURE_ROWS = [["NF", "CF", "SF", "WhF"], ["NNL", "ENL", "WNL", "SNL", "WhNL"]]
OVERALL_FIGURE_ROWS = None

# Density plots: draw the faint histogram bars behind the observation lines.
# False (default) hides them, so each observation is shown once (by its line);
# axis range, KDE curves and layout are unchanged.
DENSITY_SHOW_HISTOGRAM_BARS = False
# Observation-line heights in density plots (fraction of the axis height).
# Low (Sh) and High (Bo) lines are taller than Normal (No.) lines.
DENSITY_LINE_HEIGHT_LOW_HIGH = 0.46
DENSITY_LINE_HEIGHT_NORMAL = 0.30

# -----------------------------------------------------------------------------
# STa candidate set (threshold engine)
# -----------------------------------------------------------------------------
# "GRID"     : every grid value inside the directional STi bootstrap interval is
#              evaluated (step by indicator unit, below). Range limits and the
#              selection rule (min Low support -> max class-balanced alignment ->
#              simplest rule -> smallest shift from STi) are unchanged.
# "OBSERVED" : original behaviour - only observed values, STi, the interval ends
#              and the Sh median (thresholds between observations, e.g. WhF CDD_8
#              10-11, were never evaluated). Use to reproduce earlier results.
STA_CANDIDATE_MODE = "GRID"
STA_CANDIDATE_GRID_STEP_BY_UNIT = {"day": 0.5, "mm": 1.0}
STA_CANDIDATE_GRID_DEFAULT_STEP = 0.5
# GRID mode: always include STi's own grid value (STa = STi, zero margin), even
# when the unrounded STi lies just inside it (e.g. STi 8.45 -> candidate 8.5).
STA_INCLUDE_STI_GRID_VALUE = True
# GRID mode: STa candidates are restricted to the margin exactly as plotted
# (rounded STi +/- rounded M); STa never leaves it.
# "Edge save" (move STa one step beyond the margin to free No/Bo years) is OFF:
STA_EDGE_SAVE = False
# Final tie-break among equally good rules: STa closest to a target one buffer
# beside the nearest captured Sh year (upper: Sh - buffer, lower: Sh + buffer),
# instead of closest to STi (False; original behaviour).
STA_TIEBREAK_TOWARD_SH = True
# Buffer in grid steps (1 = 0.5 day / 1 mm; 0 = exactly on the Sh value).
STA_SH_BUFFER_STEPS = 1

# -----------------------------------------------------------------------------
# Order of experiments in all overall figures (one row / panel per experiment):
# per country north -> south, whole country last. Codes not listed follow
# alphabetically.
# -----------------------------------------------------------------------------
REGION_DISPLAY_ORDER = ["NF", "CF", "SF", "WhF", "NNL", "ENL", "WNL", "SNL", "WhNL"]


# New-application overrides: separate from fixed manuscript settings.
# Paper-profile numerical settings are unchanged. Custom single-unit CV has a
# minimum validation-fold size safeguard in the engine.
if CUSTOM_PLAN is not None:
    AGGREGATE_EXPERIMENT_GROUPS = CUSTOM_PLAN["aggregate_groups"]
    BUILD_AGGREGATE_EXPERIMENTS = bool(AGGREGATE_EXPERIMENT_GROUPS)
    FEATURE_COLUMNS = CUSTOM_PLAN["feature_columns"]
    FEATURE_UNIT_OVERRIDES = CUSTOM_PLAN["feature_units"]
    NONNEGATIVE_FEATURES = tuple(CUSTOM_PLAN["nonnegative_features"])
    EXPERIMENT_DISPLAY_LABELS = CUSTOM_PLAN["display_labels"]
    REGION_DISPLAY_ORDER = [*CUSTOM_PLAN["regions"], *AGGREGATE_EXPERIMENT_GROUPS]
    SKIP_COMPLETED_REGIONS = False
    SKIP_COMPLETED_FOLDS = False
