"""Read-only preflight for the observed-yield Finland and Netherlands paper cases."""
import numpy as np
import pandas as pd
import config as cfg


def validate_inputs():
    if cfg.COUNTRY == "Custom":
        from custom_study import verify_workspace, show_plan
        show_plan(verify_workspace(cfg.ROOT))
        print("Custom input snapshot checks passed.")
        return
    profile = cfg.PROFILE
    expected_years = set(range(profile['start_year'], profile['end_year'] + 1))
    expected_regions = set(profile['regions'])
    files = [p for p in cfg.MASTER_DIR.glob('*.xlsx') if not p.name.startswith('~$')]
    groups = {}
    for p in files:
        groups.setdefault(p.stem.split('_', 1)[0], []).append(p)
    if set(groups) != expected_regions:
        raise ValueError(f"{cfg.COUNTRY}: missing regional masters {sorted(expected_regions-set(groups))}; "
                         f"unexpected masters {sorted(set(groups)-expected_regions)}. "
                         f"Use only the regional input workbooks in {cfg.MASTER_DIR}; "
                         f"{profile['aggregate']} is generated automatically.")
    total = 0
    provinces = set()
    feature_sets = []
    for case in profile['regions']:
        if len(groups[case]) != 1 or '_' not in groups[case][0].stem:
            raise ValueError(f'{case}: expected one <CASE>_*.xlsx master')
        p = groups[case][0]
        xl = pd.ExcelFile(p)
        d = pd.read_excel(xl, sheet_name='Master_Data' if 'Master_Data' in xl.sheet_names else 0)
        required = {'Province', 'Year', 'Yield', 'Harvested_Area'}
        if not required.issubset(d):
            raise ValueError(f'{case}: missing required columns {required-set(d)}')
        y = pd.to_numeric(d.Year, errors='raise')
        if y.isna().any() or set(y) != expected_years:
            raise ValueError(f'{case}: expected exactly {profile["start_year"]}–{profile["end_year"]}')
        if d.Province.isna().any():
            raise ValueError(f'{case}: missing Province label')
        # Mirror canonical province-name normalization sufficiently to catch duplicates.
        keys = d.Province.astype(str).str.strip().str.lower().str.replace(r'[\s\-]+','_',regex=True).str.replace(r'_+','_',regex=True).str.strip('_')
        if keys.eq('').any() or pd.DataFrame({'Province':keys,'Year':y}).duplicated().any():
            raise ValueError(f'{case}: empty/duplicate province-year key')
        if provinces.intersection(keys):
            raise ValueError(f'{case}: province also occurs in another regional master')
        provinces.update(keys)
        for province, years in y.groupby(keys):
            if set(years) != expected_years:
                raise ValueError(f'{case}: {province} lacks a complete observed-year series')
        numeric = d[['Yield','Harvested_Area']].apply(pd.to_numeric,errors='raise')
        if not np.isfinite(numeric.to_numpy()).all() or (numeric.Harvested_Area<=0).any():
            raise ValueError(f'{case}: invalid yield/area values')
        # The original pipeline performs full predictor/unit validation later.
        features = set(d.select_dtypes(include='number').columns)-{'Year','Yield','Harvested_Area'}
        if not features:
            raise ValueError(f'{case}: no numeric climate predictors')
        feature_sets.append(features)
        total += len(d)
        print(f'{cfg.COUNTRY} / {case}: {len(d)} rows, {keys.nunique()} provinces, {min(y)}–{max(y)}')
    if not set.intersection(*feature_sets):
        raise ValueError('Regional masters have no common numeric predictors for the aggregate.')
    if (cfg.LOWER_YIELD_QUANTILE,cfg.UPPER_YIELD_QUANTILE)!=profile['quantiles']:
        raise ValueError(f'{cfg.COUNTRY}: incorrect paper yield quantiles')
    print(f'{cfg.COUNTRY}: {total} regional rows; {profile["aggregate"]} will pool these {total} rows. Input checks passed.')
    print('Yield units (t/ha) and area units (ha) must be verified at data preparation.')

if __name__ == '__main__':
    validate_inputs()
