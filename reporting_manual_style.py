from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import config as cfg
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import seaborn as sns

# Version tag checked by make_density_plots.py (observation lines only, no histogram bars).
DENSITY_PLOT_VERSION = "2026-11-18b observation-lines-only, previous y-scale"
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay,
)


def custom_round(value):
    try:
        value=float(value)
    except Exception:
        return value
    if not np.isfinite(value):
        return value
    base=math.floor(value)
    decimal_part=value-base
    if decimal_part < 0.25:
        return float(base)
    if decimal_part < 0.75:
        return float(base)+0.5
    return float(base+1)


def fmt_num(x):
    if x is None:
        return ""
    try:
        x=float(x)
        if not np.isfinite(x):
            return ""
        if abs(x-round(x)) < 1e-9:
            return f"{int(round(x))}"
        return f"{x:.1f}" if abs(x) > 1 else f"{x:.2f}"
    except Exception:
        return str(x)


def fmt_half(x):
    """Display thresholds/margins with the same 0.5-step rounding used in PDP labels."""
    if x is None:
        return ""
    try:
        v=custom_round(float(x))
        if not np.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            v=0.0
        return f"{int(v)}" if abs(v-int(v)) < 1e-9 else f"{v:.1f}"
    except Exception:
        return str(x)



def fmt_margin(x, side):
    """Directional margin label without signed zero."""
    if x is None:
        return ""
    try:
        v=abs(custom_round(float(x)))
        if not np.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            return "0"
        return ("-" if str(side).lower()=="lower" else "+") + fmt_half(v)
    except Exception:
        return str(x)

def get_feature_unit(feature: str):
    f=str(feature).lower()
    if any(k in f for k in ['cdd','cwd','ccd','cfd','csu','r10','r20','days']):
        return 'day'
    if any(k in f for k in ['rx1','rx5','precip','prcp','ppt','rain']):
        return 'mm'
    if any(k in f for k in ['tx','tn','tmax','tmin','temp','tmean']):
        return '°C'
    return None


def _display_class(x):
    return 'No.' if str(x) == 'Normal' else str(x)


def save_confusion_matrix(region: str, y_true, y_pred, out_dir: Path, dpi=300,
                          mode="FULL_DATA", filename=None):
    """One visual grammar for FULL_DATA and LOYO confusion matrices.

    Both panels use the historical Paper-2 FULL_DATA style; only the mode in
    the title and output filename differ. Footer contains weighted F1 only.
    """
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred)
    f1_w_raw=f1_score(y_true,y_pred,average='weighted',zero_division=0)
    f1_w=np.ceil(f1_w_raw*1000)/1000
    cm=confusion_matrix(y_true,y_pred,labels=[0,1])
    disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=['Non-low','Low'])
    fig,ax=plt.subplots(figsize=(4,2.8))
    disp.plot(cmap='Blues',ax=ax,values_format='d')
    ax.set_xlabel('Predicted',fontsize=11,fontweight='bold')
    ax.set_ylabel('True',fontsize=11,fontweight='bold')
    ax.set_title(f"{region} | {str(mode).upper()}",fontsize=12,fontweight='bold')
    ax.grid(False)
    ax.tick_params(axis='both',labelsize=10)
    fig.subplots_adjust(bottom=0.32)
    fig.text(0.55,0.08,f"(F1: {f1_w:.2f})",ha='center',va='center',fontsize=11,fontweight='bold')
    if filename is None:
        filename = f"{region}_confusion_matrix.png" if str(mode).upper()=="FULL_DATA" else f"{region}_{str(mode).upper()}_confusion_matrix.png"
    p=out_dir/filename
    fig.savefig(p,bbox_inches='tight',dpi=dpi)
    plt.close(fig)
    return p,float(f1_w_raw),cm



def _threshold_parts(feature: str, th: pd.DataFrame, rules: Dict[str,Dict[str,float]]):
    part=th[(th['Feature'].astype(str)==str(feature)) & (th['Status'].astype(str)=='OK')].copy()
    part=part.sort_values(['Direction','STi']) if not part.empty else part
    rule=rules.get(feature,{})
    return part,rule


def plot_density_thresholds(region: str, regional: pd.DataFrame, th: pd.DataFrame,
                            rules: Dict[str,Dict[str,float]], out_dir: Path,
                            selected_features: List[str], dpi=300):
    """Historical Paper-2 density style: histogram+KDE, class skewness, STi/M/STa."""
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    features=list(selected_features)
    if not features:
        return None
    sns.set_style('whitegrid')
    fig,axs=plt.subplots(1,len(features),figsize=(5*len(features),4))
    fig.subplots_adjust(hspace=0.2,wspace=0.12)
    if len(features)==1:
        axs=[axs]

    colors={'Low':'red','No.':'blue','High':'green'}
    display_to_internal={'Low':'Low','No.':'Normal','High':'High'}

    def format_yaxis(y,_): return fmt_num(y)

    for i,feature in enumerate(features):
        fig_single,ax_single=plt.subplots(figsize=(6,4))
        ax=axs[i]
        for ax_ in (ax,ax_single):
            ax_.yaxis.set_major_formatter(FuncFormatter(format_yaxis))

        handles=[]; labels=[]
        class_observations={}
        hist_ymax=0.0   # tallest histogram bar (bins=62, stat='density') -> same y-scale as before
        for cls in ['High','No.','Low']:
            internal=display_to_internal[cls]
            subset=regional.loc[regional['Yield_Class'].astype(str)==internal,feature].dropna().astype(float)
            if subset.empty:
                continue
            # Plot the same half-step operational feature values used by STa.
            subset=subset.map(custom_round)
            class_observations[cls]=subset.to_numpy(float)
            skew_val=subset.skew()
            # Keep the historical histogram+KDE background, but make the
            # individual observations explicit with controlled line heights
            # below so class observations remain visually comparable.
            # Histogram bars are kept for the axis scale and KDE but made invisible
            # (DENSITY_SHOW_HISTOGRAM_BARS=False): with 62 class-specific bins one
            # observation of a small class gave a bar much taller than several
            # observations of a large class, and each observation appeared twice
            # (bar + observation line). Only the observation lines are shown now.
            show_bars=bool(getattr(cfg,'DENSITY_SHOW_HISTOGRAM_BARS',False))
            for ax_ in (ax,ax_single):
                if show_bars:
                    sns.histplot(subset,bins=62,kde=True,alpha=0.28,stat='density',color=colors[cls],ax=ax_)
                else:
                    # Same KDE curve that histplot(kde=True) draws (seaborn uses cut=0
                    # there), but no bars at all, so nothing is drawn behind the
                    # observation lines.
                    sns.kdeplot(subset,cut=0,color=colors[cls],ax=ax_,warn_singular=False)
            if not show_bars:
                # Height the histogram bars would have had (identical binning to
                # histplot: 62 bins over the class range, density). Used only to keep
                # the previous y-axis scale, so the curves look exactly as before.
                vals=subset.to_numpy(float)
                cnt,edges=np.histogram(vals,bins=62)
                w=np.diff(edges)
                if cnt.sum()>0:
                    hist_ymax=max(hist_ymax,float(np.max(cnt/(cnt.sum()*w))))
            handles.append(plt.Line2D([0],[0],color=colors[cls],lw=2))
            labels.append(f"$\\bf{{{cls}}}$ ($\\bf{{sk}}$: {fmt_num(skew_val)})")

        part,rule=_threshold_parts(feature,th,rules)

        def shade(ax_,a,b):
            if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
                return None
            if a>b: a,b=b,a
            return ax_.axvspan(a,b,color='gray',alpha=0.35)

        def draw(ax_):
            extra_h=[]; extra_l=[]
            lower_row=part[part['Direction'].astype(str)=='lower']
            upper_row=part[part['Direction'].astype(str)=='upper']
            # lower STi and directional margin
            # IMPORTANT: density observations and operational STa use the 0.5 grid.
            # Therefore the STi line AND grey M span must use the same rounded
            # values that are shown in the legend.  Previously the legend used
            # rounded values but the geometry used raw bootstrap values (e.g.
            # STi=2.48, CI_Lower=0.26 was labelled STi=2.5, M=-2 but shaded
            # from 0.26 to 2.48).
            if not lower_row.empty:
                r=lower_row.iloc[0]
                sti_raw=float(r['STi'])
                sti_plot=float(custom_round(sti_raw))
                line=ax_.axvline(sti_plot,color='black',linestyle=':',lw=1.5)
                extra_h.append(line); extra_l.append(f"$\\bf{{ST_{{i,L}}}}$ ({fmt_half(sti_plot)})" if not upper_row.empty else f"$\\bf{{ST_{{i}}}}$ ({fmt_half(sti_plot)})")
                hw_raw=max(0.0,float(sti_raw-float(r.get('CI_Lower',sti_raw))))
                hw_plot=abs(float(custom_round(hw_raw))) if np.isfinite(hw_raw) else np.nan
                if np.isfinite(hw_plot):
                    span=shade(ax_,sti_plot-hw_plot,sti_plot)
                    if span is not None:
                        extra_h.append(span); extra_l.append(f"$\\bf{{M_L}}$ ({fmt_margin(hw_plot, 'lower')})" if not upper_row.empty else f"$\\bf{{M}}$ ({fmt_margin(hw_plot, 'lower')})")
            if not upper_row.empty:
                r=upper_row.iloc[0]
                sti_raw=float(r['STi'])
                sti_plot=float(custom_round(sti_raw))
                line=ax_.axvline(sti_plot,color='black',linestyle=':',lw=1.5)
                extra_h.append(line); extra_l.append(f"$\\bf{{ST_{{i,U}}}}$ ({fmt_half(sti_plot)})" if not lower_row.empty else f"$\\bf{{ST_{{i}}}}$ ({fmt_half(sti_plot)})")
                hw_raw=max(0.0,float(float(r.get('CI_Upper',sti_raw))-sti_raw))
                hw_plot=abs(float(custom_round(hw_raw))) if np.isfinite(hw_raw) else np.nan
                if np.isfinite(hw_plot):
                    span=shade(ax_,sti_plot,sti_plot+hw_plot)
                    if span is not None:
                        extra_h.append(span); extra_l.append(f"$\\bf{{M_U}}$ ({fmt_margin(hw_plot, 'upper')})" if not lower_row.empty else f"$\\bf{{M}}$ ({fmt_margin(hw_plot, 'upper')})")
            # STa solid. Deliberately stop below the Low/High
            # observation-line height so an observation exactly on STa remains
            # visible above the black threshold line. STa is drawn above
            # observations with a thin white halo so exact overlaps remain legible.
            sta_ymax=0.42
            sta_lw=2.35
            sta_zorder=10
            sta_effects=[pe.Stroke(linewidth=4.1, foreground="white"), pe.Normal()]
            if 'lower' in rule:
                v=float(custom_round(float(rule['lower']))); line=ax_.axvline(v,color='black',linestyle='-',lw=sta_lw,ymin=0.0,ymax=sta_ymax,zorder=sta_zorder); line.set_path_effects(sta_effects); extra_h.append(line); extra_l.append(f"$\\bf{{ST_{{a,L}}}}$ ({fmt_half(v)})" if 'upper' in rule else f"$\\bf{{ST_{{a}}}}$ ({fmt_half(v)})")
            if 'upper' in rule:
                v=float(custom_round(float(rule['upper']))); line=ax_.axvline(v,color='black',linestyle='-',lw=sta_lw,ymin=0.0,ymax=sta_ymax,zorder=sta_zorder); line.set_path_effects(sta_effects); extra_h.append(line); extra_l.append(f"$\\bf{{ST_{{a,U}}}}$ ({fmt_half(v)})" if 'lower' in rule else f"$\\bf{{ST_{{a}}}}$ ({fmt_half(v)})")
            return extra_h,extra_l

        def draw_observation_lines(ax_):
            # Use axes-fraction heights so visibility does not depend on the
            # density scale. Low and High are intentionally taller than No.
            heights={'High':float(getattr(cfg,'DENSITY_LINE_HEIGHT_LOW_HIGH',0.46)),
                     'No.':float(getattr(cfg,'DENSITY_LINE_HEIGHT_NORMAL',0.30)),
                     'Low':float(getattr(cfg,'DENSITY_LINE_HEIGHT_LOW_HIGH',0.46))}
            widths={'High':1.15,'No.':0.95,'Low':1.15}
            alphas={'High':0.42,'No.':0.40,'Low':0.48}
            for cls in ['High','No.','Low']:
                values=class_observations.get(cls,[])
                for value in values:
                    ax_.axvline(
                        float(value),
                        ymin=0.0,
                        ymax=heights[cls],
                        color=colors[cls],
                        lw=widths[cls],
                        alpha=alphas[cls],
                        zorder=6,
                    )

        for ax_ in (ax,ax_single):
            h2,l2=draw(ax_)
            draw_observation_lines(ax_)
            # Same y-range as the previous histogram version (bottom 0, top = tallest
            # bar + matplotlib's 5 % margin), so KDE curves keep their former look.
            if hist_ymax>0 and not bool(getattr(cfg,'DENSITY_SHOW_HISTOGRAM_BARS',False)):
                ax_.set_ylim(0,max(hist_ymax*1.05,ax_.get_ylim()[1]))
            else:
                ax_.set_ylim(bottom=0)
            all_h=handles+h2; all_l=labels+l2
            unit=get_feature_unit(feature); xlabel=f"{feature} ({unit})" if unit else feature
            ax_.set_xlabel(xlabel,fontsize=14,fontweight='bold')
            if ax_ is ax_single:
                ax_.set_ylabel('Density',fontsize=14,fontweight='bold')
            elif i==0:
                ax_.set_ylabel(f'Density ({region})',fontsize=14,fontweight='bold')
            else:
                ax_.set_ylabel(None)
            ax_.tick_params(axis='both',labelsize=12,bottom=True,left=True,top=False,right=False)
            for tick in ax_.get_xticklabels()+ax_.get_yticklabels(): tick.set_fontweight('bold')
            legend=ax_.legend(all_h,all_l,loc='upper right',fontsize=11,framealpha=0.5,handlelength=1.4,handleheight=0.8)
            for text in legend.get_texts(): text.set_fontweight('bold')

        fig_single.savefig(out_dir/f"{feature}_density_plot.png",dpi=dpi,bbox_inches='tight')
        plt.close(fig_single)

    combined=out_dir/f"{region}_distribution_by_yield_class_line.png"
    fig.savefig(combined,dpi=dpi,bbox_inches='tight')
    plt.close(fig)
    return combined


def _stress_token(feature: str, value: float, rule: Dict[str,float]):
    # Use the SAME 0.5 operational grid as STa derivation and voting.
    try:
        if pd.notna(value):
            value = custom_round(float(value))
    except Exception:
        pass
    try:
        base,tail=str(feature).rsplit('_',1); month=int(tail)
    except Exception:
        base=str(feature); month=None
    month_name={1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
    out=[]
    if 'lower' in rule and pd.notna(value) and float(value) <= float(rule['lower']):
        if base.startswith('RX'): kind='precipitation-deficit'
        elif base=='CDD': kind='wet-persistence'
        elif base=='CWD': kind='dry-persistence'
        elif base=='CSU': kind='warm-spell deficit'
        elif base in {'CFD','CCD'}: kind='chilling-deficit'
        else: kind='lower-side stress'
        out.append(f"{kind} in {month_name.get(month,month)}" if month is not None else kind)
    if 'upper' in rule and pd.notna(value) and float(value) >= float(rule['upper']):
        if base.startswith('RX'): kind='precipitation-excess'
        elif base=='CDD': kind='dry-persistence'
        elif base=='CWD': kind='wet-persistence'
        elif base=='CSU': kind='heatwave'
        elif base in {'CFD','CCD'}: kind='cold-wave'
        else: kind='upper-side stress'
        out.append(f"{kind} in {month_name.get(month,month)}" if month is not None else kind)
    return out


def _pretty_v(v):
    try: return fmt_num(custom_round(float(v)))
    except Exception: return fmt_num(v)


def make_sta_label(feature: str, rule: Dict[str,float]):
    parts=[]
    if 'lower' in rule: parts.append(f"< ~{_pretty_v(rule['lower'])}")
    if 'upper' in rule: parts.append(f"> ~{_pretty_v(rule['upper'])}")
    return f"(STₐ: {' or '.join(parts)})" if parts else ''


def _write_with_region_headline(writer, df, sheet_name, region, index_flag=False):
    df.to_excel(writer,sheet_name=sheet_name,startrow=1,index=index_flag)
    workbook=writer.book; ws=writer.sheets[sheet_name]
    n_cols=df.shape[1]+(1 if index_flag else 0)
    header_format=workbook.add_format({'align':'center','valign':'vcenter','bold':True})
    if n_cols>1:
        try: ws.merge_range(0,0,0,n_cols-1,region,header_format)
        except Exception: ws.write(0,0,region,header_format)
    else: ws.write(0,0,region,header_format)
    base_fmt=workbook.add_format({'align':'left','valign':'top'})
    if n_cols: ws.set_column(0,n_cols-1,None,base_fmt)
    if sheet_name=='Per-Year (Low)' and 'Compound stress types' in df.columns:
        col=df.columns.get_loc('Compound stress types')+(1 if index_flag else 0)
        wrap=workbook.add_format({'align':'left','valign':'top','text_wrap':True})
        ws.set_column(col,col,25,wrap)


def write_alignment_workbook(region: str, regional: pd.DataFrame, features: List[str], rules: Dict[str,Dict[str,float]],
                             data: pd.DataFrame, out_dir: Path):
    """Recreate the historical Paper-2 alignment_results_with_metrics workbook."""
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    d=data.copy().sort_values('Year').reset_index(drop=True)
    # Manual-code semantics: Align_* means a Low-stress rule was hit.
    for f in features:
        src=f'LowRisk_{f}'
        if src in d.columns: d[f'Align_{f}']=pd.to_numeric(d[src],errors='coerce')
    align_cols=[f'Align_{f}' for f in features]
    d['Total_Align']=d[align_cols].fillna(0).sum(axis=1)
    d['Aligned (k/n)']=d['Total_Align'].astype(int).astype(str)+f'/{len(features)}'
    d['Yield_Class_Display']=d['Yield_Class'].map(_display_class)

    # Compound stress types based on the final STa rules.
    compound=[]
    for _,row in d.iterrows():
        found=[]
        for f in features:
            found.extend(_stress_token(f,row.get(f,np.nan),rules.get(f,{})))
        # unique while preserving order
        seen=set(); found=[x for x in found if not (x in seen or seen.add(x))]
        compound.append('; '.join(found))
    d['Compound stress types']=compound

    class_counts=d['Yield_Class_Display'].value_counts().reindex(['High','No.','Low']).fillna(0).astype(int)
    class_counts_df=class_counts.rename('Count').to_frame(); class_counts_df.index.name='Yield_Class'

    # Class-wise alignment: Low should hit; High/No. should not hit.
    class_align_cols=[]
    for f in features:
        hit=f'Align_{f}'; cc=f'ClassAlign_{f}'
        d[cc]=np.where(d['Yield_Class_Display'].eq('Low'),d[hit],1-d[hit])
        class_align_cols.append(cc)
    per_class=d.groupby('Yield_Class_Display')[class_align_cols].mean().reindex(['High','No.','Low'])
    per_class.columns=[c.replace('ClassAlign_','') for c in per_class.columns]
    overall=d[class_align_cols].mean(axis=0); overall.index=[c.replace('ClassAlign_','') for c in overall.index]; overall.name='Overall'
    # Equal weight to High / Normal(No.) / Low, so the large Normal class cannot
    # hide a feature that captures Low well but behaves poorly for High/Normal.
    class_balanced=per_class.mean(axis=0,skipna=True); class_balanced.name='Class-balanced'
    alignment_summary=pd.concat([per_class,class_balanced.to_frame().T,overall.to_frame().T],axis=0)*100
    alignment_summary.loc['Overall']=np.ceil(alignment_summary.loc['Overall'])
    for idx in ['High','No.','Low','Class-balanced']:
        if idx in alignment_summary.index: alignment_summary.loc[idx]=alignment_summary.loc[idx].round(1)
    alignment_summary.index.name='Yield_Class'

    # Direct stress-hit frequency by class.  This is deliberately separate from
    # Alignment Summary: for High/Normal, alignment means NOT hitting a Low-risk
    # rule, whereas this diagnostic reports the raw stress-hit percentage.
    stress_hit_summary=(
        d.groupby('Yield_Class_Display')[align_cols].mean()
        .reindex(['High','No.','Low'])
    )
    stress_hit_summary.columns=[c.replace('Align_','') for c in stress_hit_summary.columns]
    stress_hit_summary=(stress_hit_summary*100).round(1)
    stress_hit_summary.index.name='Yield_Class'

    voting_k=len(features)
    tfy_mask=(
        d['Total_Align'].astype(int).eq(voting_k//2)
        if voting_k % 2 == 0 else pd.Series(False,index=d.index)
    )
    voting_diag=pd.DataFrame([{
        'Voting_k': voting_k,
        'Voting_Rule': 'AT_LEAST_HALF' if voting_k else '',
        'Required_Hits': int(math.ceil(voting_k/2)) if voting_k else 0,
        'TFY_Count': int(tfy_mask.sum()) if voting_k % 2 == 0 else 0,
        'TFY_Years': '; '.join(map(str,d.loc[tfy_mask,'Year'].astype(int).tolist())) if voting_k % 2 == 0 else '',
        'TFY_Definition': 'exact k/2 stress hits; tie predicts Low under AT_LEAST_HALF',
    }])

    # Pretty per-year tables with STa in headers and check marks on hits.
    headers={f:f"{f}\n {make_sta_label(f,rules.get(f,{}))}" for f in features}
    def build_display(src,include_class=False):
        cols=['Year','Detrended_Yield']+[headers[f] for f in features]+['Aligned (k/n)','Compound stress types']
        if include_class: cols.append('Yield_Class')
        out=pd.DataFrame(index=src.index,columns=cols)
        out['Year']=src['Year'].values; out['Detrended_Yield']=src['Detrended_Yield'].values
        out['Aligned (k/n)']=src['Aligned (k/n)'].values; out['Compound stress types']=src['Compound stress types'].values
        if include_class: out['Yield_Class']=src['Yield_Class_Display'].values
        for f in features:
            shown=[]
            for v,a in zip(src[f],src[f'Align_{f}']):
                vv=_pretty_v(v); shown.append(f"{vv} ✓" if pd.notna(a) and int(a)==1 else vv)
            out[headers[f]]=shown
        return out.sort_values('Year').reset_index(drop=True)
    per_year_low=build_display(d[d['Yield_Class_Display'].eq('Low')],False)
    per_year_all=build_display(d,True)

    per_class_acc=(d.groupby('Yield_Class_Display')['Prediction_Correct'].mean()*100).round(1).reindex(['High','No.','Low']).to_frame('Per Class Accuracy (%)')
    overall_acc=pd.DataFrame({'Overall Accuracy (%)':[(d['Prediction_Correct'].mean()*100).round(1)]})

    y_true=d['True_Class'].map({'Non-low':0,'Low':1}).astype(int)
    y_pred=d['Predicted_Class'].map({'Non-low':0,'Low':1}).astype(int)
    metrics_df=pd.DataFrame({'Metric':['Accuracy','Precision','Recall','F1-Score'],'Value':[
        accuracy_score(y_true,y_pred),precision_score(y_true,y_pred,zero_division=0),recall_score(y_true,y_pred,zero_division=0),f1_score(y_true,y_pred,zero_division=0)
    ]})
    class_report=pd.DataFrame(classification_report(y_true,y_pred,target_names=['Non-low','Low'],output_dict=True,zero_division=0)).transpose()

    label_to_code={'wet-persistence':'+P','precipitation-excess':'+P','dry-persistence':'-P','precipitation-deficit':'-P','heatwave':'+T','cold-wave':'-T','chilling-deficit':'-T','warm-spell deficit':'+T'}
    dom_counts={'+P':0,'-P':0,'+T':0,'-T':0}
    for entry in per_year_low['Compound stress types'].dropna().astype(str):
        for item in [x.strip() for x in entry.split(';') if x.strip()]:
            lbl=item.split(' in ')[0].strip(); code=label_to_code.get(lbl)
            if code: dom_counts[code]+=1
    total=sum(dom_counts.values())
    dom_df=pd.DataFrame({'Region':[region]*4,'Code':['+P','-P','+T','-T'],'Count':[dom_counts['+P'],dom_counts['-P'],dom_counts['+T'],dom_counts['-T']]})
    dom_df['Share_%']=(dom_df['Count']/total*100).round(1) if total else 0.0

    def sta_expr(f):
        r=rules.get(f,{}); parts=[]
        if 'lower' in r: parts.append(f"{f} < ~{_pretty_v(r['lower'])}")
        if 'upper' in r: parts.append(f"{f} > ~{_pretty_v(r['upper'])}")
        return ' or '.join(parts)
    sta_summary=pd.DataFrame([[region,', '.join(sta_expr(f) for f in features if rules.get(f))]],columns=['Region','STa_Thresholds'])

    workbook=out_dir/'alignment_results_with_metrics.xlsx'
    with pd.ExcelWriter(workbook,engine='xlsxwriter') as writer:
        _write_with_region_headline(writer,class_counts_df,'Class Counts',region,True)
        _write_with_region_headline(writer,per_year_low,'Per-Year (Low)',region,False)
        _write_with_region_headline(writer,per_year_all,'Per-Year (All)',region,False)
        _write_with_region_headline(writer,alignment_summary,'Alignment Summary',region,True)
        _write_with_region_headline(writer,stress_hit_summary,'Stress-hit Summary',region,True)
        _write_with_region_headline(writer,voting_diag,'Voting Diagnostics',region,False)

        # Highlight Overall row as Screen / Confirm / Modify, matching historical logic.
        try:
            ws=writer.sheets['Alignment Summary']; wb=writer.book
            overall_series=alignment_summary.loc['Overall'].astype(float).sort_values(ascending=False)
            screen=list(overall_series.index[:1]); confirm=list(overall_series.index[1:3]); modify=[f for f in overall_series.index if f not in screen+confirm]
            fmt_screen=wb.add_format({'bg_color':'#C6E0B4'}); fmt_confirm=wb.add_format({'bg_color':'#D9E1F2'}); fmt_modify=wb.add_format({'bg_color':'#FFD966'})
            excel_row=alignment_summary.index.get_loc('Overall')+2
            for j,col in enumerate(alignment_summary.columns,start=1):
                val=alignment_summary.loc['Overall',col]
                ws.write(excel_row,j,val,fmt_screen if col in screen else fmt_confirm if col in confirm else fmt_modify)
        except Exception:
            pass

        _write_with_region_headline(writer,per_class_acc,'Per Class Accuracy',region,True)
        _write_with_region_headline(writer,overall_acc,'Overall Accuracy',region,False)
        data_export=d.drop(columns=['Yield_Class_Display'],errors='ignore')
        _write_with_region_headline(writer,data_export,'Data with Alignment',region,False)
        _write_with_region_headline(writer,metrics_df,'Low class_Metrics',region,False)
        _write_with_region_headline(writer,class_report,'Classification Report',region,True)
        _write_with_region_headline(writer,dom_df,'Dominant stress types',region,False)
        _write_with_region_headline(writer,sta_summary,'STa Summary',region,False)

        # Historical summary line below Per-Year (Low).
        try:
            ws=writer.sheets['Per-Year (Low)']; wb=writer.book
            parts=[]
            for code in ['+P','-P','-T','+T']:
                row=dom_df[dom_df['Code'].eq(code)]
                if row.empty: continue
                share=float(row['Share_%'].iloc[0]); parts.append(f"{code} ({int(share) if share.is_integer() else f'{share:.1f}'})")
            comp_col=per_year_low.columns.get_loc('Compound stress types')
            summary_row=1+len(per_year_low)+2
            bold=wb.add_format({'bold':True,'text_wrap':True,'align':'left','valign':'top'})
            normal=wb.add_format({'text_wrap':True,'align':'left','valign':'top'})
            ws.write_rich_string(summary_row,comp_col,bold,'Dominant stress types (%): ',normal,', '.join(parts))
        except Exception:
            pass

    return workbook
