# -*- coding: utf-8 -*-
"""
Build province-year master datasets for Paper 2.

Purpose
-------
Merge the cleaned province-year climate-feature table with province-level
Yield and Harvested Area (HA), without performing detrending, standardization,
regional aggregation, feature selection, or threshold detection.

Expected climate file
---------------------
One row per Province x Year, with at least:
    Region, Province, Year, <climate features...>
Preferred sheet name: Climate_Features

Expected Yield/HA file
----------------------
Wide format, e.g.:
    Year,
    Yield_Satakunta, HA_Satakunta,
    Yield_Pirkanmaa, HA_Pirkanmaa,
    ...

Outputs for each region
-----------------------
<REGION>_province_year_master.xlsx
    - Master_Data
    - Units
    - Province_Summary
    - Merge_Audit
    - Unmatched_Climate
    - Unmatched_Yield_HA

No scientific processing is performed here. This script only constructs and
audits the master input dataset. Readable source order is preserved in the master for auditability. The v18
analysis pipeline itself canonicalizes Province + Year before RF/SHAP, so input
workbook row order cannot define CV folds or RF bootstrap identities.
"""

from pathlib import Path
import re
import sys
import pandas as pd
import numpy as np
import config as cfg


# =============================================================================
# USER SETTINGS
# =============================================================================

# Folder containing the climate-feature files and Yield/HA files.
BASE_DIR = cfg.ROOT / "source_data"

# Output folder. Created automatically.
OUTPUT_DIR = cfg.MASTER_DIR

# Add any experiments here. The keys are short experiment codes; no country or
# region names are hard-coded elsewhere in the analysis pipeline.
# Example:
# REGION_FILES = {
#     "R1": {"climate": "R1_climate_features_province_year.xlsx",
#            "yield_ha": "R1_yield_HA.xlsx"},
#     "R2": {"climate": "R2_climate_features_province_year.xlsx",
#            "yield_ha": "R2_yield_HA.xlsx"},
# }
REGION_FILES = {}

# A configured region whose source files are absent is skipped rather than
# causing the whole builder to fail. This lets one builder template cover both
# countries while you prepare source files incrementally.
SKIP_MISSING_CONFIGURED_REGIONS = True

# If True, stop the current region when any Province-Year row fails to match.
# Recommended while preparing the master datasets.
STRICT_MATCHING = True

# If True, duplicated Province-Year keys are treated as fatal errors.
FAIL_ON_DUPLICATES = True

# Public master-data unit contract. The prepared Yield_* and HA_* source
# columns supplied to this helper must ALREADY use these units. No automatic
# conversion is performed here.
YIELD_SOURCE_UNIT = "t/ha"
HARVESTED_AREA_SOURCE_UNIT = "ha"



# =============================================================================
# HELPERS
# =============================================================================

def normalize_province_name(value):
    """Normalize names only for matching; the readable Province name is preserved."""
    if pd.isna(value):
        return ""
    s = str(value).strip()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_").lower()


def read_climate_file(path: Path) -> pd.DataFrame:
    """Read Climate_Features sheet if present, otherwise the first sheet."""
    xls = pd.ExcelFile(path)
    sheet = "Climate_Features" if "Climate_Features" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet)

    required = {"Region", "Province", "Year"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing climate columns: {sorted(missing)}")

    df = df.copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    if df["Year"].isna().any():
        bad = df.loc[df["Year"].isna()].index.tolist()[:10]
        raise ValueError(f"{path.name}: non-numeric/missing Year at rows {bad}")
    df["Year"] = df["Year"].astype(int)

    df["Province"] = df["Province"].astype(str).str.strip()
    df["_Province_Key"] = df["Province"].map(normalize_province_name)

    dup = df.duplicated(["_Province_Key", "Year"], keep=False)
    if dup.any() and FAIL_ON_DUPLICATES:
        examples = df.loc[dup, ["Province", "Year"]].head(20)
        raise ValueError(
            f"{path.name}: duplicated Province-Year rows detected:\n{examples.to_string(index=False)}"
        )

    return df


def yield_ha_wide_to_long(path: Path) -> pd.DataFrame:
    """Convert Year + Yield_<Province>/HA_<Province> wide table to long format."""
    df = pd.read_excel(path)
    if "Year" not in df.columns:
        raise ValueError(f"{path.name}: required column 'Year' not found")

    df = df.copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    if df["Year"].isna().any():
        bad = df.loc[df["Year"].isna()].index.tolist()[:10]
        raise ValueError(f"{path.name}: non-numeric/missing Year at rows {bad}")
    df["Year"] = df["Year"].astype(int)

    yield_map = {}
    ha_map = {}

    for col in df.columns:
        if col == "Year":
            continue
        if str(col).startswith("Yield_"):
            province = str(col)[len("Yield_"):].strip()
            yield_map[normalize_province_name(province)] = (province, col)
        elif str(col).startswith("HA_"):
            province = str(col)[len("HA_"):].strip()
            ha_map[normalize_province_name(province)] = (province, col)

    if not yield_map:
        raise ValueError(f"{path.name}: no columns beginning with 'Yield_' were found")
    if not ha_map:
        raise ValueError(f"{path.name}: no columns beginning with 'HA_' were found")

    only_yield = sorted(set(yield_map) - set(ha_map))
    only_ha = sorted(set(ha_map) - set(yield_map))
    if only_yield or only_ha:
        raise ValueError(
            f"{path.name}: Yield/HA province pairs are incomplete.\n"
            f"Only Yield: {only_yield}\nOnly HA: {only_ha}"
        )

    records = []
    # IMPORTANT: preserve the original Yield_<Province> column order.
    # The historical RF workflow pooled province blocks in this order;
    # alphabetically sorting them changes seeded RF bootstrap outcomes.
    ordered_keys = []
    for col in df.columns:
        if str(col).startswith("Yield_"):
            province = str(col)[len("Yield_"):].strip()
            key = normalize_province_name(province)
            if key not in ordered_keys:
                ordered_keys.append(key)

    for order_idx, key in enumerate(ordered_keys):
        province_display = yield_map[key][0]
        yield_col = yield_map[key][1]
        ha_col = ha_map[key][1]

        tmp = df[["Year", yield_col, ha_col]].copy()
        tmp.columns = ["Year", "Yield", "Harvested_Area"]
        tmp.insert(0, "Province_YieldHA", province_display)
        tmp.insert(0, "_Province_Order", order_idx)
        tmp.insert(0, "_Province_Key", key)
        records.append(tmp)

    long_df = pd.concat(records, ignore_index=True)

    # Numeric conversion; retain NaN for audit rather than silently filling.
    long_df["Yield"] = pd.to_numeric(long_df["Yield"], errors="coerce")
    long_df["Harvested_Area"] = pd.to_numeric(long_df["Harvested_Area"], errors="coerce")

    dup = long_df.duplicated(["_Province_Key", "Year"], keep=False)
    if dup.any() and FAIL_ON_DUPLICATES:
        examples = long_df.loc[dup, ["Province_YieldHA", "Year"]].head(20)
        raise ValueError(
            f"{path.name}: duplicated Province-Year Yield/HA rows detected:\n"
            f"{examples.to_string(index=False)}"
        )

    return long_df


def make_audit_row(region, climate_path, yield_path, climate_df, yha_df, merged, unmatched_c, unmatched_y):
    climate_provinces = sorted(climate_df["Province"].dropna().astype(str).unique())
    yha_provinces = sorted(yha_df["Province_YieldHA"].dropna().astype(str).unique())

    return {
        "Region": region,
        "Climate_File": climate_path.name,
        "Yield_HA_File": yield_path.name,
        "Climate_Rows": len(climate_df),
        "Yield_HA_Long_Rows": len(yha_df),
        "Merged_Rows": len(merged),
        "Climate_Province_Count": len(climate_provinces),
        "Yield_HA_Province_Count": len(yha_provinces),
        "Matched_Province_Count": merged["Province"].nunique() if not merged.empty else 0,
        "First_Merged_Year": merged["Year"].min() if not merged.empty else np.nan,
        "Last_Merged_Year": merged["Year"].max() if not merged.empty else np.nan,
        "Unmatched_Climate_Rows": len(unmatched_c),
        "Unmatched_Yield_HA_Rows": len(unmatched_y),
        "Missing_Yield_In_Merged": int(merged["Yield"].isna().sum()) if "Yield" in merged else np.nan,
        "Missing_HA_In_Merged": int(merged["Harvested_Area"].isna().sum()) if "Harvested_Area" in merged else np.nan,
        "Nonpositive_HA_In_Merged": int((merged["Harvested_Area"] <= 0).fillna(False).sum()) if "Harvested_Area" in merged else np.nan,
    }


def build_one_region(region: str, climate_path: Path, yield_path: Path, output_path: Path):
    print("\n" + "=" * 80)
    print(f"BUILDING MASTER DATASET: {region}")
    print("=" * 80)
    print(f"Climate : {climate_path}")
    print(f"Yield/HA: {yield_path}")

    if not climate_path.exists():
        raise FileNotFoundError(f"Climate file not found: {climate_path}")
    if not yield_path.exists():
        raise FileNotFoundError(f"Yield/HA file not found: {yield_path}")

    climate = read_climate_file(climate_path)
    yha = yield_ha_wide_to_long(yield_path)

    # Verify climate Region code where possible.
    region_values = sorted(climate["Region"].dropna().astype(str).str.strip().unique())
    if region_values and any(r != region for r in region_values):
        print(f"WARNING: climate Region values are {region_values}, expected '{region}'.")

    # Outer merge gives a complete audit of missing pairs on either side.
    merged_outer = climate.merge(
        yha,
        on=["_Province_Key", "Year"],
        how="outer",
        indicator=True,
        suffixes=("", "_YHA"),
    )

    unmatched_climate = merged_outer.loc[merged_outer["_merge"] == "left_only"].copy()
    unmatched_yha = merged_outer.loc[merged_outer["_merge"] == "right_only"].copy()

    # Final master contains only matched Province-Year records.
    matched = merged_outer.loc[merged_outer["_merge"] == "both"].copy()

    # Prefer the climate-file province label because it is the modelling key.
    # Province_YieldHA is retained only in audit sheets.
    matched["Province"] = matched["Province"].astype(str).str.strip()

    # Order core columns first, then all original climate features.
    helper_cols = {
        "_Province_Key", "Province_YieldHA", "_merge",
        "Yield", "Harvested_Area", "Region", "Province", "Year"
    }
    climate_feature_cols = [
        c for c in climate.columns
        if c not in {"Region", "Province", "Year", "_Province_Key"}
    ]

    master_cols = ["Region", "Province", "Year", "Yield", "Harvested_Area"] + climate_feature_cols
    master = matched[master_cols + ["_Province_Order"]].copy()
    master = master.sort_values(["_Province_Order", "Year"], kind="stable").drop(columns="_Province_Order").reset_index(drop=True)

    # Province-level summary.
    province_summary = (
        master.groupby(["Region", "Province"], dropna=False)
        .agg(
            N_Rows=("Year", "size"),
            First_Year=("Year", "min"),
            Last_Year=("Year", "max"),
            Missing_Yield=("Yield", lambda s: int(s.isna().sum())),
            Missing_HA=("Harvested_Area", lambda s: int(s.isna().sum())),
            Nonpositive_HA=("Harvested_Area", lambda s: int((s <= 0).fillna(False).sum())),
        )
        .reset_index()
    )

    audit_row = make_audit_row(
        region, climate_path, yield_path, climate, yha, master,
        unmatched_climate, unmatched_yha,
    )
    audit = pd.DataFrame([audit_row])

    # Human-readable mismatch sheets.
    uc_cols = [c for c in ["Region", "Province", "Year"] if c in unmatched_climate.columns]
    if uc_cols:
        unmatched_climate_out = unmatched_climate[uc_cols].copy()
    else:
        unmatched_climate_out = pd.DataFrame(columns=["Region", "Province", "Year"])

    uy_cols = [c for c in ["Province_YieldHA", "Year", "Yield", "Harvested_Area"] if c in unmatched_yha.columns]
    if uy_cols:
        unmatched_yha_out = unmatched_yha[uy_cols].copy()
    else:
        unmatched_yha_out = pd.DataFrame(columns=["Province_YieldHA", "Year", "Yield", "Harvested_Area"])

    # Strict validation before saving final output.
    problems = []
    if len(unmatched_climate):
        problems.append(f"{len(unmatched_climate)} climate Province-Year rows have no Yield/HA match")
    if len(unmatched_yha):
        problems.append(f"{len(unmatched_yha)} Yield/HA Province-Year rows have no climate match")
    if master["Yield"].isna().any():
        problems.append(f"{int(master['Yield'].isna().sum())} matched rows have missing Yield")
    if master["Harvested_Area"].isna().any():
        problems.append(f"{int(master['Harvested_Area'].isna().sum())} matched rows have missing Harvested_Area")
    if (master["Harvested_Area"] <= 0).fillna(False).any():
        problems.append(f"{int((master['Harvested_Area'] <= 0).fillna(False).sum())} rows have non-positive Harvested_Area")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Always save audit information, even when STRICT_MATCHING later raises.
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        master.to_excel(writer, sheet_name="Master_Data", index=False)
        _yield_unit = YIELD_SOURCE_UNIT
        _area_unit = HARVESTED_AREA_SOURCE_UNIT
        pd.DataFrame({
            "Parameter": ["Yield", "Harvested_Area"],
            "Unit": [_yield_unit, _area_unit],
            "Notes": [
                "Required prepared-master unit: tonnes per hectare (t/ha).",
                "Required prepared-master unit: hectares (ha); this is an area weight, never kg/ha.",
            ],
        }).to_excel(writer, sheet_name="Units", index=False)
        province_summary.to_excel(writer, sheet_name="Province_Summary", index=False)
        audit.to_excel(writer, sheet_name="Merge_Audit", index=False)
        unmatched_climate_out.to_excel(writer, sheet_name="Unmatched_Climate", index=False)
        unmatched_yha_out.to_excel(writer, sheet_name="Unmatched_Yield_HA", index=False)

    print(f"Saved: {output_path}")
    print(f"Master rows: {len(master)}")
    print(f"Provinces  : {master['Province'].nunique()}")
    if not master.empty:
        print(f"Years      : {master['Year'].min()}-{master['Year'].max()}")

    if problems:
        print("\nAUDIT WARNINGS:")
        for p in problems:
            print(f"  - {p}")
        if STRICT_MATCHING:
            raise ValueError(
                f"{region}: master file was written with audit sheets, but strict validation failed. "
                "Inspect the Unmatched_* sheets before continuing."
            )
    else:
        print("Audit: PASS - all Province-Year records matched cleanly.")

    return audit_row


# =============================================================================
# MAIN
# =============================================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not REGION_FILES:
        print("No REGION_FILES are configured. Edit 00_build_province_year_master.py, or skip this helper if master_datasets already contains *_province_year_master.xlsx files.")
        return
    all_audits = []
    failures = []

    for region, files in REGION_FILES.items():
        climate_path = BASE_DIR / files["climate"]
        yield_path = BASE_DIR / files["yield_ha"]
        output_path = OUTPUT_DIR / f"{region}_province_year_master.xlsx"

        if SKIP_MISSING_CONFIGURED_REGIONS and (not climate_path.exists() or not yield_path.exists()):
            missing = []
            if not climate_path.exists(): missing.append(climate_path.name)
            if not yield_path.exists(): missing.append(yield_path.name)
            print(f"[{region}] skipped: missing configured source file(s): {', '.join(missing)}")
            continue

        try:
            audit = build_one_region(region, climate_path, yield_path, output_path)
            all_audits.append(audit)
        except Exception as exc:
            failures.append({"Region": region, "Error": str(exc)})
            print(f"\nERROR for {region}: {exc}")

    # Overall batch audit.
    audit_path = OUTPUT_DIR / "master_build_summary.xlsx"
    with pd.ExcelWriter(audit_path, engine="openpyxl") as writer:
        pd.DataFrame(all_audits).to_excel(writer, sheet_name="Completed", index=False)
        pd.DataFrame(failures).to_excel(writer, sheet_name="Failed", index=False)

    print("\n" + "=" * 80)
    print("MASTER BUILD FINISHED")
    print("=" * 80)
    print(f"Completed regions: {len(all_audits)}")
    print(f"Failed regions   : {len(failures)}")
    print(f"Summary          : {audit_path}")

    if failures:
        print("\nFailed regions:")
        for item in failures:
            print(f"  {item['Region']}: {item['Error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
