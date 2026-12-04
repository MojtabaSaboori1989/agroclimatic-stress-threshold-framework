"""One entry point for the two-country Paper 2 workflow.
Each country is run in a separate Python process, so config and parallel workers
cannot accidentally use the other country's quantiles or output paths.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from country_profiles import COUNTRY_PROFILES, PACKAGE_ROOT, canonical_country, country_root


def command(country, script, *args):
    env = os.environ.copy()
    env['PAPER2_COUNTRY'] = country
    call = [sys.executable, str(PACKAGE_ROOT / script), *map(str,args)]
    print(f'\n[{country}] {script} {" ".join(map(str,args))}', flush=True)
    subprocess.run(call, cwd=PACKAGE_ROOT, env=env, check=True)


def expect_results(countries, full=False, nested=False):
    """Prevent a partial country run from masquerading as the paper-wide figure/table."""
    missing = []
    for c in countries:
        p = COUNTRY_PROFILES[c]
        r = country_root(c)
        for e in (*p['regions'],p['aggregate']):
            if full:
                f=r/'results'/e/'04_evaluation'/'alignment_results_with_metrics.xlsx'
                if not f.is_file(): missing.append(str(f))
            if nested:
                f=r/'results_fully_nested'/e/'03_evaluation'/'FULLY_NESTED_LOYO_validation.xlsx'
                if not f.is_file(): missing.append(str(f))
    if missing:
        raise FileNotFoundError('Required saved results missing:\n'+'\n'.join(missing))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--country',default='both',help='Finland, Netherlands, or both (default)')
    ap.add_argument('--mode',choices=['FULL_DATA','NESTED_LOYO','BOTH'],default='BOTH')
    ap.add_argument('--stage',choices=['check','pipeline','threshold-checks','validation','exceedance'],default='pipeline')
    ap.add_argument('--experiments',nargs='+',help='Subset of experiment codes; pipeline only')
    a=ap.parse_args()
    countries=list(COUNTRY_PROFILES) if a.country.lower()=='both' else [canonical_country(a.country)]
    selected=set(a.experiments or [])
    if selected and a.stage!='pipeline': ap.error('--experiments is only supported for pipeline')
    available={e for c in countries for e in (*COUNTRY_PROFILES[c]['regions'],COUNTRY_PROFILES[c]['aggregate'])}
    if selected-available: ap.error(f'Unknown experiment(s) for selected country: {sorted(selected-available)}')
    active=[c for c in countries if not selected or selected.intersection((*COUNTRY_PROFILES[c]['regions'],COUNTRY_PROFILES[c]['aggregate']))]
    if a.stage in ('check','pipeline'):
        # Check both input sets before starting a potentially long run.
        for c in active: command(c,'check_inputs.py')
        if a.stage=='check': return
        for c in active:
            p=COUNTRY_PROFILES[c]
            subset=[e for e in (*p['regions'],p['aggregate']) if e in selected]
            extra=['--experiments',*subset] if selected else []
            command(c,'run_pipeline.py','--mode',a.mode,*extra)
    elif a.stage=='threshold-checks':
        expect_results(countries,full=True)
        for c in countries: command(c,'make_threshold_checks.py')
    else:
        # Combined postprocessing uses explicit country paths, not a pooled fit.
        expect_results(countries,full=a.stage=='validation',nested=True)
        roots=[country_root(c) for c in countries]
        out=(PACKAGE_ROOT/'combined_results') if len(countries)>1 else roots[0]/'reporting'
        out.mkdir(parents=True,exist_ok=True)
        if a.stage=='validation':
            command(countries[0],'compare_validation_levels.py','--full',*[r/'results' for r in roots],
                    '--nested',*[r/'results_fully_nested' for r in roots],'--out',out/'validation_levels_comparison.xlsx')
        else:
            command(countries[0],'loyo_exceedance_severity.py','--nested',*[r/'results_fully_nested' for r in roots],
                    '--master-dir',*[r/'master_datasets' for r in roots],'--out',out/'exceedance_diagnostics')

if __name__=='__main__':
    try:
        main()
    except (ValueError,FileNotFoundError,subprocess.CalledProcessError) as exc:
        sys.exit(f'ERROR: {exc}')
