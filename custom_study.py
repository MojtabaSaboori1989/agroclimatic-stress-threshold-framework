"""Configure and run a new application without editing the scientific engine.
Use the interactive wizard (no arguments) or a JSON specification (--spec).
A prepared workspace can be run later with --workspace. All paths are explicit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parent
CORE = ['Region','Province','Year','Yield','Harvested_Area']
RESERVED = set(CORE + ['Country','Crop','SSA_Trend_Yield','Detrended_Yield','Weighted_Yield','Total_Harvested_Area','N_Provinces','P_low','P_high','PV','Yield_Class'])
CODE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9-]{0,59}$')
MODES = ('FULL_DATA','NESTED_LOYO','BOTH')


def require_code(s):
    if not isinstance(s,str) or not CODE.fullmatch(s):
        raise ValueError(f'Invalid case code {s!r}: use 1–60 letters, digits or hyphens (no underscores).')
    return s


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_input(p):
    p=Path(p)
    if p.suffix.lower() not in ('.xlsx','.csv'):
        raise ValueError(f'{p}: use XLSX or CSV.')
    units={}
    if p.suffix.lower()=='.xlsx':
        with pd.ExcelFile(p) as xl:
            d=pd.read_excel(xl,sheet_name='Master_Data' if 'Master_Data' in xl.sheet_names else 0)
            if 'Units' in xl.sheet_names:
                u=pd.read_excel(xl,sheet_name='Units')
                if not {'Parameter','Unit'}.issubset(u):
                    raise ValueError(f'{p}: Units sheet must have Parameter and Unit columns.')
                units=dict(zip(u.Parameter.astype(str),u.Unit.astype(str)))
    else:
        d=pd.read_csv(p)
    if d.empty: raise ValueError(f'{p}: empty data.')
    if not {'Year','Yield'}.issubset(d):
        raise ValueError(f'{p}: Year and Yield are required (yield in t/ha).')
    if units.get('Yield','t/ha').strip().lower() not in ('t/ha','ton/ha','tonne/ha','metric ton/ha','metric tonne/ha'):
        raise ValueError(f'{p}: convert Yield to t/ha before input.')
    return d,units


def load_cases(spec, base):
    src=Path(spec['input']).expanduser()
    if not src.is_absolute(): src=base/src
    src=src.resolve()
    if src.is_dir():
        if spec.get('split_by'): raise ValueError('split_by is supported for a single input workbook/CSV, not a folder.')
        files=sorted(p for p in src.iterdir() if p.suffix.lower() in ('.xlsx','.csv') and not p.name.startswith('~$'))
    elif src.is_file(): files=[src]
    else: raise FileNotFoundError(src)
    if not files: raise ValueError('No master workbooks/CSV files found.')
    cases={}; labels={}; origins={}; inferred_units={}; conflicts=set()
    unitcol=spec.get('unit_column','Province')
    split=spec.get('split_by')
    for p in files:
        d,u=read_input(p)
        if 'Crop' in d.columns and (d['Crop'].isna().any() or d['Crop'].astype(str).str.strip().str.casefold().nunique()!=1):
            raise ValueError(f'{p}: input must contain one crop; separate crops into different applications.')
        if 'Crop' in d.columns and d['Crop'].astype(str).str.strip().str.casefold().iloc[0]!=spec['crop'].strip().casefold():
            raise ValueError(f'{p}: Crop column differs from the requested crop name.')
        for f,v in u.items():
            if f in inferred_units and inferred_units[f]!=v: conflicts.add(f)
            inferred_units[f]=v
        if split:
            if split not in d or d[split].isna().any(): raise ValueError(f'{p}: missing/empty split_by column {split!r}')
            groups=list(d.groupby(split,sort=False))
        else:
            groups=[(spec.get('case_name') or p.stem.split('_',1)[0],d)]
        for label,g in groups:
            label=str(label).strip()
            if not label: raise ValueError('Empty case label.')
            # Keep the original label for reporting. Safe, deterministic codes avoid
            # underscores/path traversal and retain a mapping for arbitrary names.
            if split:
                code=label if CODE.fullmatch(label) else f'Case{len(cases)+1:03d}'
                k=1
                while code.casefold() in {c.casefold() for c in cases}:
                    code=f'Case{len(cases)+1:03d}-{k}'; k+=1
            else: code=require_code(label)
            if code.casefold() in {c.casefold() for c in cases}: raise ValueError(f'Duplicate case code {code!r}.')
            g=g.copy()
            g.attrs['area_unit']=u.get('Harvested_Area','ha')
            if unitcol and unitcol in g:
                if g[unitcol].isna().any(): raise ValueError(f'{code}: missing spatial unit identifiers.')
                g['Province']=g[unitcol].astype(str).str.strip()
            elif unitcol not in (None,'Province'):
                raise ValueError(f'{code}: missing configured unit column {unitcol!r}.')
            elif unitcol is None or 'Province' not in g:
                g['Province']=code
            g['Region']=code
            cases[code]=g; labels[code]=label; origins[code]={'file':str(p),'sha256':digest(p),'group':label if split else None}
    if conflicts: raise ValueError(f'Inconsistent Units metadata for {sorted(conflicts)}; harmonize units before running.')
    return cases,labels,origins,inferred_units


def build_plan(spec,base):
    layout=spec.get('layout','auto')
    if layout not in ('auto','pooled','single'): raise ValueError('layout must be auto, pooled or single.')
    mode=spec.get('mode','BOTH')
    if mode not in MODES: raise ValueError(f'Unknown mode: {mode}')
    q=spec.get('quantiles',[.10,.90])
    if len(q)!=2 or not (0<float(q[0])<float(q[1])<1): raise ValueError('quantiles require 0 < lower < upper < 1.')
    if spec.get('crop','').strip()=='': raise ValueError('Set crop to a descriptive name (one crop per application).')
    if spec.get('confirm_units') is not True: raise ValueError('Set confirm_units=true only after verifying Yield=t/ha, Harvested_Area=ha where aggregation is requested, and consistent predictor units.')
    cases,labels,origins,metadata=load_cases(spec,base)
    if spec.get('case_name') and len(cases)>1: raise ValueError('case_name is for one input file only.')
    exclude=RESERVED|set(spec.get('exclude_columns',[]))|{spec.get('unit_column'),spec.get('split_by')}
    common=set.intersection(*(set(d.columns) for d in cases.values()))
    features=spec.get('feature_columns')
    if features is None:
        # Inspect the union, not only the intersection: don't silently drop a
        # predictor absent from one of several inputs.
        candidates=[]
        for d in cases.values():
            for f in d.columns:
                if f in exclude or str(f).startswith('_') or f in candidates: continue
                if pd.to_numeric(d[f],errors='coerce').notna().any(): candidates.append(f)
        features=candidates
    if not isinstance(features,list) or len(features)<2 or len(set(features))!=len(features):
        raise ValueError('Choose at least two unique feature_columns.')
    if set(features)&exclude: raise ValueError(f'Identifier/response/auxiliary selected as predictor: {set(features)&exclude}')
    if set(features)-common: raise ValueError(f'Predictors missing from one or more cases: {sorted(set(features)-common)}. Specify a shared feature_columns list or use separate projects.')
    reports={}; years_by={}; warnings=[]
    groups=spec.get('aggregate_groups',{})
    if not isinstance(groups,dict): raise ValueError('aggregate_groups must be a mapping of new case codes to lists of component case codes.')
    if any(not isinstance(parts,list) for parts in groups.values()): raise ValueError('Aggregate components must be lists of case codes.')
    aggregate_members={c for parts in groups.values() for c in parts}
    for c,d in cases.items():
        n=d.Province.nunique()
        if layout=='pooled' and n<2: raise ValueError(f'{c}: pooled layout requires at least two subunits. Choose auto or single.')
        if layout=='single' and n!=1: raise ValueError(f'{c}: single layout requires one unit per case. Split by the spatial identifier or use auto/pooled.')
        needs_area=n>1 or c in aggregate_members
        if needs_area and 'Harvested_Area' not in d:
            raise ValueError(f'{c}: Harvested_Area is required for pooled analysis or additional aggregation; provide observed positive areas in ha.')
        # A single series does not need weights. Retain valid measured areas if
        # supplied, but never invent weights or allow missing areas in aggregates.
        area_valid=False
        if 'Harvested_Area' in d:
            a=pd.to_numeric(d['Harvested_Area'],errors='coerce')
            area_valid=bool((np.isfinite(a)&(a>0)).all()) and str(d.attrs.get('area_unit','ha')).strip().lower() in ('ha','hectare','hectares')
            if area_valid: d['Harvested_Area']=a
        if needs_area and not area_valid:
            raise ValueError(f'{c}: pooled/aggregate analysis requires complete finite positive Harvested_Area values in ha.')
        if not area_valid:
            d=d.drop(columns=['Harvested_Area'],errors='ignore')
            warnings.append(f'{c}: Harvested_Area unavailable or invalid; independent annual analysis uses observed values directly, with no area weighting.')
        for f in ['Year','Yield',*features]:
            d[f]=pd.to_numeric(d[f],errors='raise')
            if not np.isfinite(d[f]).all(): raise ValueError(f'{c}: {f} has missing/nonfinite values. Prepare complete observed input first.')
        if (d.Year%1!=0).any(): raise ValueError(f'{c}: Year must be integer.')
        d.Year=d.Year.astype(int)
        if d.Province.eq('').any() or pd.DataFrame({'unit':d.Province.str.casefold(),'year':d.Year}).duplicated().any(): raise ValueError(f'{c}: empty or duplicate unit-year key.')
        if d.Province.str.casefold().nunique()!=n: raise ValueError(f'{c}: inconsistent unit labels differing only in case.')
        if (d.Yield<0).any(): raise ValueError(f'{c}: yield must be nonnegative.')
        years=set(d.Year); expected=set(range(min(years),max(years)+1)); years_by[c]=years
        if years!=expected or any(set(g.Year)!=years for _,g in d.groupby('Province')): raise ValueError(f'{c}: each unit must have the same continuous annual record within the case.')
        if len(years)<10: raise ValueError(f'{c}: at least 10 consecutive years required by this preflight; longer records strongly recommended.')
        if len(years)<20: warnings.append(f'{c}: short record ({len(years)} years); tail classes and validation may be unstable.')
        varying=[f for f in features if any(g[f].nunique()>1 for _,g in d.groupby('Province'))]
        if len(varying)<2: raise ValueError(f'{c}: fewer than two varying predictors.')
        if len(varying)!=len(features): warnings.append(f'{c}: constant predictors present; feature screening may remove them.')
        reports[c]={'layout':'pooled A/B' if n>1 else 'single-unit A/B','units':int(n),'years':len(years),'start':min(years),'end':max(years),'rows':len(d),'harvested_area':'observed' if area_valid else 'not provided / not used'}
        cases[c]=d[[f for f in CORE if f in d]+features].copy()
    groups=spec.get('aggregate_groups',{})
    if not isinstance(groups,dict): raise ValueError('aggregate_groups must be a mapping of new case codes to lists of component case codes.')
    used={c.casefold() for c in cases}
    for whole,parts in groups.items():
        require_code(whole)
        if whole.casefold() in used: raise ValueError(f'Aggregate code collision: {whole}')
        used.add(whole.casefold())
        if not isinstance(parts,list) or len(parts)<2 or len(set(parts))!=len(parts) or not set(parts).issubset(cases): raise ValueError(f'{whole}: use at least two distinct existing base case codes; nested aggregates are not supported.')
        if any(years_by[p]!=years_by[parts[0]] for p in parts): raise ValueError(f'{whole}: component years differ; do not pool unmatched periods.')
        g=pd.concat([cases[p] for p in parts]); keys=g.assign(_unit=g.Province.str.casefold())
        if keys.duplicated(['_unit','Year']).any(): raise ValueError(f'{whole}: overlapping component units; use globally unique subunit labels and disjoint components.')
        reports[whole]={'layout':'pooled A/B (aggregate)','units':int(g.Province.nunique()),'years':len(years_by[parts[0]]),'start':int(g.Year.min()),'end':int(g.Year.max()),'rows':len(g),'harvested_area':'observed'}
    overrides={f:metadata[f] for f in features if f in metadata}
    overrides.update(spec.get('feature_units',{}))
    # Normalize common metadata spellings to the engine's unit conventions.
    unit_alias={'days':'day','d':'day','day':'day','mm':'mm','millimetres':'mm','millimeters':'mm','degc':'°C','°c':'°C','c':'°C'}
    overrides={f:unit_alias.get(str(u).strip().lower(),str(u).strip()) for f,u in overrides.items()}
    if set(overrides)-set(features): raise ValueError('feature_units contains unknown predictors.')
    nonnegative=spec.get('nonnegative_features',[])
    if set(nonnegative)-set(features): raise ValueError('nonnegative_features contains unknown predictors.')
    for f in features:
        name=f.lower(); u=overrides.get(f)
        known=any(k in name for k in ['cdd','cwd','cfd','ccd','csu','csd','r10','r20','days','rx1','rx5','precip','prcp','ppt','rain','tx','tn','tmean','tmax','tmin','temp'])
        if not u and not known: warnings.append(f'{f}: unknown unit; supply feature_units if needed. Default threshold grid is 0.5 in original units.')
        if u and u not in ('day','mm','°C'): warnings.append(f'{f}: custom unit {u}; paper grid/rounding may be unsuitable. Check indicator scaling before interpretation.')
        is_nonnegative=f in nonnegative or u in ('day','mm') or (not u and any(k in name for k in ['cdd','cwd','cfd','ccd','csu','csd','r10','r20','days','rx1','rx5','precip','prcp','ppt','rain']))
        if is_nonnegative and any((d[f]<0).any() for d in cases.values()): raise ValueError(f'{f}: negative values conflict with its nonnegative domain.')
    plan={'schema_version':1,'crop':spec['crop'],'layout':layout,'mode':mode,'regions':list(cases),'aggregate_groups':groups,'quantiles':list(map(float,q)),'feature_columns':features,'feature_units':overrides,'nonnegative_features':nonnegative,'display_labels':labels,'source_files':origins,'cases':reports,'warnings':warnings}
    return plan,cases


def show_plan(plan):
    print(f"\nCrop: {plan['crop']} | evaluation: {plan['mode']} | percentiles: {plan['quantiles']}")
    for c,r in plan['cases'].items(): print(f"  {c}: {r['layout']}; {r['units']} units; {r['start']}–{r['end']} ({r['years']} years); {r['rows']} rows")
    print('Predictors:', ', '.join(plan['feature_columns']))
    for w in plan['warnings']: print('WARNING:',w)


def prepare(spec,base,workspace):
    plan,cases=build_plan(spec,base)
    workspace=Path(workspace).resolve()
    workspace.mkdir(parents=True,exist_ok=False)
    master=workspace/'master_datasets'; master.mkdir()
    hashes={}
    for c,d in cases.items():
        p=master/f'{c}_province_year_master.xlsx'
        units={'Yield':'t/ha',**plan['feature_units']}
        if 'Harvested_Area' in d: units['Harvested_Area']='ha'
        with pd.ExcelWriter(p,engine='openpyxl') as w:
            d.to_excel(w,sheet_name='Master_Data',index=False)
            pd.DataFrame(list(units.items()),columns=['Parameter','Unit']).to_excel(w,sheet_name='Units',index=False)
        hashes[p.name]=digest(p)
    plan['master_sha256']=hashes
    (workspace/'study_manifest.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False),encoding='utf-8')
    (workspace/'requested_settings.json').write_text(json.dumps(spec,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Prepared workspace:',workspace)
    return plan


def verify_workspace(workspace):
    workspace=Path(workspace).resolve()
    plan=json.loads((workspace/'study_manifest.json').read_text(encoding='utf-8'))
    master=workspace/'master_datasets'
    actual={p.name:digest(p) for p in master.glob('*.xlsx') if not p.name.startswith('~$')}
    if actual!=plan['master_sha256']: raise ValueError('Prepared input files changed. Create a fresh workspace from the updated source data; never mix cached results.')
    return plan


def run_workspace(workspace,stage,mode=None,experiments=None):
    workspace=Path(workspace).resolve(); plan=verify_workspace(workspace)
    if experiments and not set(experiments).issubset(plan['cases']): raise ValueError('Unknown experiment code(s).')
    env=os.environ.copy(); env.pop('PAPER2_COUNTRY',None); env['PAPER2_CUSTOM_WORKSPACE']=str(workspace)
    def run(script,*args): subprocess.run([sys.executable,str(PACKAGE/script),*map(str,args)],cwd=PACKAGE,env=env,check=True)
    if stage=='check': show_plan(plan); print('Workspace checks passed.'); return
    if stage=='pipeline': run('run_pipeline.py','--mode',mode or plan['mode'],*(['--experiments',*experiments] if experiments else []))
    elif stage=='threshold-checks':
        if not all((workspace/'results'/c/'04_evaluation'/'alignment_results_with_metrics.xlsx').is_file() for c in plan['cases']): raise ValueError('Complete FULL_DATA for every case before threshold checks.')
        run('make_threshold_checks.py')
    elif stage=='validation':
        full=workspace/'results'; nested=workspace/'results_fully_nested'
        if not all((full/c/'04_evaluation'/'alignment_results_with_metrics.xlsx').is_file() and (nested/c/'03_evaluation'/'FULLY_NESTED_LOYO_validation.xlsx').is_file() for c in plan['cases']):
            raise ValueError('Complete BOTH evaluation modes for every case before the combined validation report.')
        run('compare_validation_levels.py','--full',full,'--nested',nested,'--out',workspace/'validation_levels_comparison.xlsx')
    elif stage=='exceedance':
        if not all((workspace/'results_fully_nested'/c/'03_evaluation'/'FULLY_NESTED_LOYO_validation.xlsx').is_file() for c in plan['cases']): raise ValueError('Complete NESTED_LOYO for every case before exceedance diagnostics.')
        run('loyo_exceedance_severity.py','--nested',workspace/'results_fully_nested','--out',workspace/'exceedance_diagnostics')


def wizard():
    print('\nNew application | one crop, prepared annual master data')
    src=input('Input XLSX/CSV file or folder of masters: ').strip().strip('"')
    crop=input('Crop name: ').strip()
    layout={'1':'pooled','2':'single','3':'auto'}[input('Layout: 1=pooled subunits, 2=independent single units, 3=detect per case [3]: ').strip() or '3']
    split=input('For ONE combined file, split into cases by column (e.g. Country/Region/Province); Enter = no split: ').strip()
    unit=input('Subunit identifier column [Province]; type NONE for one unit per case: ').strip() or 'Province'
    unit=None if unit.upper()=='NONE' else unit
    qlo=float(input('Lower yield percentile [10]: ').strip() or 10)/100
    qhi=float(input('Upper yield percentile [90]: ').strip() or 90)/100
    mode={'1':'FULL_DATA','2':'NESTED_LOYO','3':'BOTH'}[input('Evaluation: 1=FULL_DATA, 2=NESTED_LOYO, 3=BOTH [3]: ').strip() or '3']
    confirm=input('Confirm yield in t/ha, area in ha if aggregation is requested, one crop and harmonized predictor units [y/N]: ').lower().strip()=='y'
    spec={'input':src,'crop':crop,'layout':layout,'split_by':split or None,'unit_column':unit,'quantiles':[qlo,qhi],'mode':mode,'confirm_units':confirm}
    # Show available columns before deciding which are predictors, including
    # numeric metadata that the user should explicitly omit.
    if not split and Path(src).expanduser().is_file():
        case=input('Optional short case code (letters/digits/hyphens); Enter = filename prefix: ').strip()
        if case: spec['case_name']=case
    cases,_,_,_=load_cases(spec,Path.cwd())
    candidates=set.intersection(*(set(d.columns) for d in cases.values()))-RESERVED-{split,unit}
    print('Common non-core columns:',', '.join(sorted(candidates)))
    f=input('Predictor names separated by commas; Enter = discover numeric columns and review plan: ').strip()
    if f: spec['feature_columns']=[s.strip() for s in f.split(',') if s.strip()]
    units=input('Optional predictor unit overrides (e.g. CDD_7=day,RX5day_5=mm); Enter = infer known units: ').strip()
    if units: spec['feature_units']={k.strip():v.strip() for k,v in (part.split('=',1) for part in units.split(','))}
    print('Base case codes:',', '.join(cases))
    groups={}
    while True:
        a=input('Optional aggregate NEWCODE=case1,case2,... (Enter to finish): ').strip()
        if not a: break
        k,v=a.split('=',1); groups[k.strip()]=[s.strip() for s in v.split(',') if s.strip()]
    spec['aggregate_groups']=groups
    plan,_=build_plan(spec,Path.cwd()); show_plan(plan)
    workspace=input('New output workspace path: ').strip().strip('"')
    if not workspace: raise ValueError('Workspace path is required.')
    choice=input('Confirm plan: 1=prepare only, 2=prepare and run, other=cancel: ').strip()
    if choice not in ('1','2'): print('Cancelled; no files written.'); return
    prepare(spec,Path.cwd(),workspace)
    if choice=='2': run_workspace(workspace,'pipeline')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--spec',type=Path,help='JSON specification for new input data')
    ap.add_argument('--workspace',type=Path,help='New workspace for --spec, or prepared workspace when used alone')
    ap.add_argument('--stage',choices=['check','prepare','pipeline','threshold-checks','validation','exceedance'],default='pipeline')
    ap.add_argument('--mode',choices=MODES,help='Override evaluation mode in a prepared workspace')
    ap.add_argument('--experiments',nargs='+')
    a=ap.parse_args()
    if not a.spec and not a.workspace:
        if len(sys.argv)>1: ap.error('Use --spec or --workspace, or no arguments for the wizard.')
        return wizard()
    if a.spec:
        spec=json.loads(a.spec.read_text(encoding='utf-8'))
        plan,_=build_plan(spec,a.spec.resolve().parent); show_plan(plan)
        if a.stage=='check': return
        if a.stage not in ('prepare','pipeline') or not a.workspace: ap.error('New spec requires --workspace and stage prepare or pipeline.')
        prepare(spec,a.spec.resolve().parent,a.workspace)
        if a.stage=='prepare': return
    elif a.stage=='prepare': ap.error('prepare requires --spec.')
    run_workspace(a.workspace,a.stage,a.mode,a.experiments)


if __name__=='__main__':
    try: main()
    except (ValueError,KeyError,FileNotFoundError,FileExistsError,subprocess.CalledProcessError) as e: sys.exit(f'ERROR: {e}')
