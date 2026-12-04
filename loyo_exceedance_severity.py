"""Paper 2: exploratory threshold-exceedance magnitude (no model refitting).
Run beside config.py, or supply --nested / --summary and --master-dir paths.
Primary source: exact saved Year-by-Year LOYO and Fold Thresholds sheets + Dataset B.
Alternative: exported nested_low_folds_summary.xlsx + original province-year masters.
See README_exceedance.md. All outputs are separate from the fitted models.
"""
from pathlib import Path
import argparse
import math
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from country_profiles import country_root, selected_country, CUSTOM_PLAN

ROOT = country_root(selected_country())
ORDER = ['NF','CF','SF','WhF','NNL','ENL','WNL','SNL','WhNL']
AGG = {'WhF':['NF','CF','SF'], 'WhNL':['NNL','WNL','ENL','SNL']}
if CUSTOM_PLAN is not None:
    ORDER = [*CUSTOM_PLAN['regions'], *CUSTOM_PLAN['aggregate_groups']]
    AGG = CUSTOM_PLAN['aggregate_groups']
VALIDATION = Path('03_evaluation/FULLY_NESTED_LOYO_validation.xlsx')
REGIONAL = Path('01_data/DatasetB_regional_weighted_and_yield_classes.xlsx')


def split(x):
    return [] if pd.isna(x) else [v.strip() for v in str(x).split(';') if v.strip()]


def half_round(x):
    # Same as feature_rule_hit in the supplied pipeline, including negative values.
    return np.floor(2*np.asarray(x, dtype=float)+0.5)/2


def read_summary(path):
    """Normalize the exported summary. Symbols are those produced by the pipeline."""
    d = pd.read_excel(path, sheet_name='All folds')
    for exp, g in d.groupby('Experiment', sort=False):
        rows = []
        for _, r in g.iterrows():
            rules = {}
            features = []
            for item in split(r['Fold features with STa']):
                f = item.split()[0]
                features.append(f)
                matches = re.findall(r'(≲|≳|≤|≥|<=|>=)\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)',item)
                if matches:
                    rules[f] = {('lower' if sign in ('≲','≤','<=') else 'upper'):float(t) for sign,t in matches}
                elif '(no STa)' not in item:
                    raise ValueError(f'Cannot parse rule: {exp} {item}')
            votes,k = map(int,str(r['Votes']).split('/'))
            pred = str(r['Predicted'])
            # Current pipeline uses at least half, including ties. Validate below.
            required = math.ceil(k/2)
            if pred != ('Low' if votes >= required else 'Non-low'):
                raise ValueError(f'{exp}: summary does not match AT_LEAST_HALF voting.')
            rows.append(dict(year=int(r['Held-out year']), true=str(r['Observed class']), pred=pred,
                             k=k, votes=votes, required=required, features=features,
                             hits=split(r['Crossed (hit) features']), rules=rules))
        yield str(exp), rows


def read_validation(path):
    p = pd.read_excel(path,sheet_name='Year-by-Year LOYO')
    t = pd.read_excel(path,sheet_name='Fold Thresholds')
    if not p['Status'].eq('OK').all():
        raise ValueError(f'{path}: incomplete or invalid LOYO predictions.')
    if 'Detrending_Scope' in p and not p['Detrending_Scope'].astype(str).str.contains('HELDOUT_EXCLUDED_INTERPOLATED').all():
        raise ValueError(f'{path}: not the held-out-excluded nested LOYO version.')
    t = t[t['Status'].eq('OK') & t['STa'].notna()]
    rows = []
    for _,r in p.iterrows():
        y = int(r['Year']); rules = {}
        for _,q in t[t['Heldout_Year'].eq(y)].iterrows():
            f,side = str(q['Feature']),str(q['Direction'])
            if side not in ('lower','upper') or side in rules.get(f,{}):
                raise ValueError(f'{path}: invalid/duplicate rule {y} {f} {side}')
            rules.setdefault(f,{})[side] = float(q['STa'])
        rows.append(dict(year=y,true=str(r.get('Fixed_FullData_Yield_Class',r['True_Class'])),
                         pred=str(r['Predicted_Class']), k=int(r['Selected_k']),votes=int(r['Stress_Hits']),
                         required=int(r['Votes_Required']), features=split(r['Selected_Features']),
                         hits=split(r['Hit_Features']), rules=rules))
    return rows


def regional_from_masters(exp, dirs):
    def load(e):
        candidates = [p for d in dirs for p in d.glob('*.xlsx') if p.stem.split('_')[0]==e]
        if len(candidates)>1: raise ValueError(f'Ambiguous masters for {e}: {candidates}')
        if not candidates: return None
        p=candidates[0]; x=pd.ExcelFile(p)
        d=pd.read_excel(x,sheet_name='Master_Data' if 'Master_Data' in x.sheet_names else 0)
        if 'Province' not in d: d['Province']=e
        return d
    # Same national pooling as assemble_aggregate_masters: NOT a mean of regions.
    d=load(exp)
    if d is None and exp in AGG:
        parts=[load(p) for p in AGG[exp]]
        if all(x is not None for x in parts): d=pd.concat(parts,ignore_index=True)
    if d is None: raise FileNotFoundError(f'No master for {exp} in {dirs}')
    if d.duplicated(['Province','Year']).any(): raise ValueError(f'{exp}: duplicate province-year')
    no_area='Harvested_Area' not in d
    if no_area:
        if exp in AGG or d.Province.nunique()!=1 or d.Year.duplicated().any():
            raise ValueError(f'{exp}: observed harvested areas required for pooled analysis')
    else:
        d['Harvested_Area']=pd.to_numeric(d['Harvested_Area'],errors='raise')
        if not (np.isfinite(d['Harvested_Area']) & (d['Harvested_Area']>0)).all():
            raise ValueError(f'{exp}: invalid Harvested_Area')
    # Same per-year area-weighted aggregation as build_regional_dataset.
    records=[]
    for year,g in d.groupby('Year'):
        r={'Year':int(year)}
        for f in g.columns:
            if f in ('Year','Province','Region','Yield','Harvested_Area'): continue
            v=pd.to_numeric(g[f],errors='coerce'); ok=v.notna() & np.isfinite(v)
            if ok.any(): r[f]=float(v[ok].iloc[0]) if no_area else float(np.average(v[ok],weights=g['Harvested_Area'][ok]))
        records.append(r)
    return pd.DataFrame(records).set_index('Year')


def process(exp, rows, regional, rounded=False, ddof=1, round_votes=True):
    folds=[]; details=[]
    if regional.index.duplicated().any(): raise ValueError(f'{exp}: duplicate regional years')
    if len({r['year'] for r in rows})!=len(rows): raise ValueError(f'{exp}: duplicate folds')
    if set(regional.index.astype(int)) != {r['year'] for r in rows}:
        raise ValueError(f'{exp}: regional record and fold years differ.')
    for r in rows:
        y=r['year']; k=r['k']; votes=r['votes']; hits=set(r['hits']); features=r['features']; rules=r['rules']
        if len(features)!=k or len(set(features))!=k or len(hits)!=votes or not hits.issubset(features):
            raise ValueError(f'{exp} {y}: inconsistent saved vote or feature counts.')
        if r['pred']!=('Low' if votes>=r['required'] else 'Non-low'):
            raise ValueError(f'{exp} {y}: inconsistent saved prediction.')
        if r['true'] not in ('Low','Normal','High','Non-low'): raise ValueError(f'{exp} {y}: invalid class')
        train=regional.drop(index=y)
        magnitudes=[]; recomputed=set()
        for f in features:
            if f not in rules:
                if f in hits: raise ValueError(f'{exp} {y}: recorded hit without rule: {f}')
                continue
            if f not in regional: raise ValueError(f'{exp} {y}: missing feature {f}')
            x=float(regional.at[y,f]); tr=pd.to_numeric(train[f],errors='raise').to_numpy(float)
            if not np.isfinite(x) or not np.isfinite(tr).all(): raise ValueError(f'{exp} {y}: missing value {f}')
            v=float(half_round(x)) if round_votes else x
            sides=rules[f]
            for side,t in sides.items():
                tv=float(half_round(t)) if round_votes else t
                if (v<=tv if side=='lower' else v>=tv): recomputed.add(f)
            if f not in hits: continue
            # Use only saved hit features. Select the stress side actually reached
            # on the operational grid; continuous distance may be zero at a rounded hit.
            side_info=[]
            for side,t in sides.items():
                tv=float(half_round(t)) if round_votes else t
                grid_dist=(tv-v) if side=='lower' else (v-tv)
                raw_dist=(t-x) if side=='lower' else (x-t)
                side_info.append((grid_dist,raw_dist,side,t,tv))
            grid_dist,raw_dist,side,t,tv=max(side_info,key=lambda z:z[0])
            if grid_dist < -1e-8:
                raise ValueError(f'{exp} {y}: saved hit cannot be reproduced on operational grid: {f}')
            sd=float(np.std(tr,ddof=ddof))
            delta=max(0.,grid_dist if rounded else raw_dist)
            if sd<=0 or not np.isfinite(sd):
                if delta>0: raise ValueError(f'{exp} {y}: positive exceedance with zero SD: {f}')
                z=0.0 # constant series, exact-boundary hit; documented explicitly
            else: z=delta/sd
            magnitudes.append(z)
            details.append(dict(Experiment=exp,Year=y,Feature=f,Direction=side,STa=t,
                                Operational_STa=tv,Heldout_value=x,Operational_value=v,Training_SD=sd,
                                Training_n=len(tr),Raw_directional_distance=raw_dist,Grid_directional_distance=grid_dist,
                                Exceedance=delta,Standardized_exceedance=z,Zero_SD=sd<=0))
        if recomputed!=hits:
            raise ValueError(f'{exp} {y}: operational hit mismatch; saved={sorted(hits)}, recomputed={sorted(recomputed)}. Check input/config versions.')
        folds.append(dict(Experiment=exp,Year=y,Observed_class=r['true'],Predicted_class=r['pred'],
                          k=k,Stress_hits=votes,Votes_required=r['required'],Vote_share=votes/k,
                          Votes_short=max(0,r['required']-votes),Max_exceedance_SD=max(magnitudes,default=0.),
                          Mean_exceedance_SD=float(np.mean(magnitudes)) if magnitudes else 0.,
                          Hit_features='; '.join(r['hits']),Audit_match=True))
    return pd.DataFrame(folds),pd.DataFrame(details)


def auc(d):
    y=d['Observed_class'].eq('Low')
    return float(roc_auc_score(y,d['Max_exceedance_SD'])) if y.nunique()==2 else np.nan


def analyses(d):
    below=d[d['Predicted_class'].eq('Non-low')]; main=below[below['Stress_hits']>0]
    subsets={'Primary: at least one hit':main,'Including zero hits':below,
             'One vote short':main[main['Votes_short'].eq(1)],
             'Regional only':main[~main['Experiment'].isin(AGG)]}
    rows=[]
    for label,g in subsets.items():
        low=g[g['Observed_class'].eq('Low')]; non=g[~g['Observed_class'].eq('Low')]
        rows.append(dict(Analysis=label,N_missed_Low=len(low),N_correct_Nonlow=len(non),
                         Median_missed_Low=low['Max_exceedance_SD'].median(),Median_correct_Nonlow=non['Max_exceedance_SD'].median(),AUC=auc(g)))
    # Descriptive AUC restricted to pairs with identical hit counts; each pair equal weight.
    num=den=0.
    for _,g in main.groupby('Stress_hits'):
        n=int(g['Observed_class'].eq('Low').sum()); m=len(g)-n
        if n*m: num+=auc(g)*n*m; den+=n*m
    rows.append(dict(Analysis='Within identical hit count (pair-weighted)',AUC=num/den if den else np.nan,Comparable_pairs=int(den)))
    return main,pd.DataFrame(rows)


def plot(d,main,out):
    low=d['Observed_class'].eq('Low'); grey='#a4a9b0'; red='#b51b1b'; ink='#202a36'
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,5.6),gridspec_kw={'width_ratios':[1.65,1]})
    rng=np.random.default_rng(42)
    ymax=max(float(d['Max_exceedance_SD'].max()),1.)
    a.axvspan(-.025,.5,color='#f1f2f4',zorder=0); a.axvline(.5,ls='--',color=ink,lw=1.3)
    for mask,col,lab,size in [(~low,grey,'Non-low cases',23),(low,red,'Low-yield cases',42)]:
        g=d[mask]; a.scatter(g['Vote_share'],g['Max_exceedance_SD'],s=size,c=col,alpha=.8 if col==grey else 1,
                             edgecolors='white' if col==red else 'none',linewidths=.5,label=f'{lab} (n = {len(g)})',zorder=3 if col==red else 2)
    a.set_xlim(-.025,1.025); a.set_xticks(np.arange(0,1.01,.2)); a.set_xlabel(r'Share of indicators crossing ST$_a$ (votes / k)')
    a.text(.24,.98,'Classified Non-low',transform=a.transAxes,ha='center',va='top',fontsize=10,color=ink)
    a.text(.75,.98,'Classified Low',transform=a.transAxes,ha='center',va='top',fontsize=10,color=ink)
    a.legend(loc='lower left',bbox_to_anchor=(-.04,1.04),ncol=2,frameon=False,fontsize=9,handletextpad=.3,columnspacing=1)
    groups=[main[~main['Observed_class'].eq('Low')],main[main['Observed_class'].eq('Low')]]
    for i,(g,col) in enumerate(zip(groups,[grey,red])):
        v=g['Max_exceedance_SD'].to_numpy(); b.scatter(i+rng.uniform(-.16,.16,len(v)),v,s=23 if i==0 else 42,c=col,alpha=.8 if i==0 else 1,edgecolors='none',zorder=2)
        if len(v): b.hlines(np.median(v),i-.29,i+.29,color=ink,lw=3,zorder=3)
    b.set_xticks([0,1],[f'Correctly classified\nNon-low (n = {len(groups[0])})',f'Missed Low\n(n = {len(groups[1])})']); b.set_xlim(-.6,1.6)
    h=ymax*1.08; b.plot([0,0,1,1],[h-.02*ymax,h,h,h-.02*ymax],color=ink,lw=1.2)
    b.text(.5,h+.025*ymax,f'AUC = {auc(main):.2f}',ha='center',va='bottom',fontsize=11)
    for i,ax in enumerate((a,b)):
        ax.set_ylim(-.03*ymax,1.21*ymax); ax.set_ylabel('Maximum standardized threshold\nexceedance (SD)'); ax.spines[['top','right']].set_visible(False)
        ax.text(-.16,1.13,'ab'[i],transform=ax.transAxes,fontweight='bold',fontsize=15)
    fig.subplots_adjust(left=.095,right=.98,bottom=.18,top=.81,wspace=.36)
    fig.savefig(out/'loyo_exceedance_severity.png',dpi=600,bbox_inches='tight'); fig.savefig(out/'loyo_exceedance_severity.pdf',bbox_inches='tight'); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--nested',nargs='+',type=Path,help='One or more saved nested result roots (preferred).')
    ap.add_argument('--summary',nargs='+',type=Path,help='Fallback summary workbook(s); requires matching master files.')
    ap.add_argument('--master-dir',nargs='+',type=Path,default=[ROOT/'master_datasets'])
    ap.add_argument('--out',type=Path,default=ROOT/'exceedance_diagnostics')
    ap.add_argument('--rounded-exceedance',action='store_true',help='Sensitivity: use operationally rounded rather than raw distances.')
    ap.add_argument('--ddof',type=int,choices=[0,1],default=1,help='Training SD convention; default sample SD (1).')
    ap.add_argument('--unrounded-votes',action='store_true',help='Only for runs explicitly configured with ROUND_FEATURE_VALUES_FOR_STA=False.')
    args=ap.parse_args()
    if args.nested and args.summary: ap.error('Use --nested OR --summary, not both.')
    sources=[]
    if args.summary:
        for p in args.summary:
            for exp,rows in read_summary(p): sources.append((exp,rows,regional_from_masters(exp,args.master_dir)))
    else:
        roots=args.nested or [ROOT/'results_fully_nested']
        for root in roots:
            if not root.is_dir(): raise FileNotFoundError(root)
            for p in sorted(root.glob('*/'+str(VALIDATION))):
                exp=p.parent.parent.name; data=p.parent.parent/REGIONAL
                reg=pd.read_excel(data).set_index('Year') if data.exists() else regional_from_masters(exp,args.master_dir)
                sources.append((exp,read_validation(p),reg))
    if not sources: raise ValueError('No fully nested LOYO files found.')
    if len({s[0] for s in sources})!=len(sources): raise ValueError('Duplicate experiment across sources.')
    if any(r['required']!=math.ceil(r['k']/2) for _,rows,_ in sources for r in rows):
        raise ValueError('Figure assumes AT_LEAST_HALF voting; saved rule differs.')
    sources.sort(key=lambda s: ORDER.index(s[0]) if s[0] in ORDER else len(ORDER))
    fs=[]; ds=[]
    for exp,rows,reg in sources:
        f,d=process(exp,rows,reg,args.rounded_exceedance,args.ddof,not args.unrounded_votes); fs.append(f);ds.append(d)
        print(f'{exp}: {len(f)} folds, {len(d)} hits, all saved operational votes verified')
    folds=pd.concat(fs,ignore_index=True); detail=pd.concat(ds,ignore_index=True)
    main_group,stats=analyses(folds)
    args.out.mkdir(parents=True,exist_ok=True)
    meta=pd.DataFrame({'Setting':['Distance','Training SD ddof','Vote rounding','Source','Inference'],
        'Value':['operational grid' if args.rounded_exceedance else 'raw directional distance clipped at zero',args.ddof,
                 not args.unrounded_votes,'summary + master' if args.summary else 'saved nested validation + regional dataset',
                 'descriptive exploratory AUC; no independence-based p-value']})
    with pd.ExcelWriter(args.out/'loyo_exceedance_severity.xlsx',engine='openpyxl') as w:
        for name,df in [('Folds',folds),('Crossed indicators',detail),('AUC sensitivity',stats),('Settings',meta)]:
            df.to_excel(w,sheet_name=name,index=False)
    plot(folds,main_group,args.out)
    print(stats.to_string(index=False)); print('Output:',args.out)

if __name__=='__main__': main()
