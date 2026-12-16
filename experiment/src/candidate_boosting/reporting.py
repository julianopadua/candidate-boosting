"""Paired analysis and generated manuscript tables from completed frozen runs."""
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .study import atomic_json, sha256, metrics

ORDER=["A","B","C","D","DART","AVG","D-cosine","D-pearson"]
COLORS=dict(zip(ORDER,["#333333","#999999","#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9"]))


def corrected_interval(differences,test_train_ratio):
    d=np.asarray(differences,dtype=float)
    if len(d)<2 or not np.isfinite(d).all():raise ValueError("At least two finite paired folds are required")
    mean=float(d.mean())
    se=float(np.sqrt((1/len(d)+test_train_ratio)*d.var(ddof=1)))
    width=float(student_t.ppf(.975,len(d)-1)*se)
    return dict(mean_difference=mean,ci_low=mean-width,ci_high=mean+width,corrected_se=se,folds=len(d))


def escaped(s):
    return str(s).replace("_",r"\_").replace("%",r"\%")


def table(headers,rows,caption,label):
    out=[r"\begin{table}[htbp]\centering\small",r"\caption{"+caption+r"}\label{"+label+"}",
         r"\begin{tabular}{"+"l"+"r"*(len(headers)-1)+"}",r"\toprule",
         " & ".join(headers)+r" \\",r"\midrule"]
    out += [" & ".join(escaped(x) for x in row)+r" \\" for row in rows]
    return "\n".join(out+[r"\bottomrule\end{tabular}\end{table}"])


def load_results(run):
    m=json.loads((run/'manifest.json').read_text());rows=[];primary=[];curves=[];stability=[];diagnostics=[];tuning=[]
    config=m['config']
    for name in config['datasets']:
        for fold in range(config['outer_folds']):
            folder=run/name/f'fold-{fold}'
            selection=json.loads((folder/'selected.json').read_text())
            for p in folder.glob('tuning-*.json'):
                r=json.loads(p.read_text());tuning.append(dict(dataset=name,fold=fold,**r))
            predictions={}
            for p in sorted(folder.glob('*-s*.json')):
                match=re.fullmatch(r'(.+)-s(\d+)',p.stem)
                if not match:continue
                variant,seed=match[1],int(match[2]);r=json.loads(p.read_text())
                predpath=p.with_suffix('.npz')
                if sha256(predpath)!=r['prediction_sha256']:raise ValueError(f"Result checksum mismatch: {p}")
                metric='rmse' if name=='wine' else 'log_loss'
                row=dict(dataset=name,fold=fold,seed=seed,variant=variant,primary_metric=metric,
                    primary=r['metrics'][metric],train_primary=r['training_metrics'][metric],
                    fit_seconds=r['fit_seconds'],prediction_seconds=r['prediction_seconds'],
                    retained_trees=r['retained_trees'],constructed_trees=r['constructed_trees'],total_leaves=r['total_leaves'],
                    stop_reason=r['stop_reason'],train_rows=r['train_rows'],test_rows=r['test_rows'],
                    rss_bytes=r['process_rss_bytes'],**r['metrics'])
                rows.append(row)
                alias='C' if variant==selection['C'] else 'D' if variant==selection['D'] else variant
                if alias in ORDER:
                    primary.append({**row,'method':alias})
                    with np.load(predpath) as z:
                        predictions.setdefault(alias,[]).append(z['prediction'])
                    for point in r['curves']:
                        curves.append(dict(dataset=name,fold=fold,seed=seed,method=alias,round=point['round'],elapsed=point['elapsed'],primary=point[metric]))
                    for point in r['diagnostics']:
                        if point['accepted']:
                            diagnostic={key:point[key] for key in ['round','selected_gain','best_gain','gain_ratio','redundancy','unique_candidates','gain_variance','training_loss','new_tree_leaves','elapsed']}
                            scores=point['candidate_redundancies'];gains=point['candidate_gains']
                            gain_index=max(range(len(gains)),key=lambda i:(gains[i],-i))
                            diagnostic['gain_only_redundancy_same_pool']=scores[gain_index]
                            diagnostic['redundancy_change_same_pool']=point['redundancy']-scores[gain_index]
                            diagnostics.append(dict(dataset=name,fold=fold,seed=seed,method=alias,**diagnostic))
            for method,values in predictions.items():
                stability.append(dict(dataset=name,fold=fold,method=method,seeds=len(values),
                                      mean_prediction_sd=float(np.std(values,axis=0,ddof=1 if len(values)>1 else 0).mean())))
    expected=sum(config['outer_folds']*len(config['final_seeds'][name])*(6+len(config['candidate_grid'])+len(config['gain_fractions'])+2*len(config['extended_rounds'])) for name in config['datasets'])
    if len(rows)!=expected:raise ValueError(f"Incomplete matrix: {len(rows)} result rows, expected {expected}")
    return m,pd.DataFrame(rows),pd.DataFrame(primary),pd.DataFrame(curves),pd.DataFrame(stability),pd.DataFrame(diagnostics),tuning


def report(run):
    run=Path(run)
    if json.loads((run/'status.json').read_text())['state']!='complete':raise ValueError('Cannot report a partial run as a complete experiment')
    m,raw,primary,curves,stability,diag,tuning=load_results(run)
    out=run/'summary';out.mkdir(exist_ok=True)
    for name,frame in [('fold-seed-results',raw),('primary-results',primary),('learning-curves',curves),('stability',stability),('round-diagnostics',diag)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    foldmeans=primary.groupby(['dataset','method','fold'],as_index=False).agg(primary=('primary','mean'),fit_seconds=('fit_seconds','mean'))
    summaries=[];contrasts=[]
    for (name,method),part in primary.groupby(['dataset','method']):
        summaries.append(dict(dataset=name,method=method,mean_primary=float(part.primary.mean()),
            mean_train_primary=float(part.train_primary.mean()),mean_fit_seconds=float(part.fit_seconds.mean()),
            mean_prediction_seconds=float(part.prediction_seconds.mean()),
            mean_retained_trees=float(part.retained_trees.mean()),mean_constructed_trees=float(part.constructed_trees.mean()),
            mean_leaves=float(part.total_leaves.mean()),stops=int((part.stop_reason!='round_budget').sum()),
            mean_within_fold_seed_sd=float(part.groupby('fold').primary.std().fillna(0).mean())))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'performance.csv',index=False)
    for name in m['config']['datasets']:
        wide=foldmeans[foldmeans.dataset==name].pivot(index='fold',columns='method',values='primary')
        ratio=primary[primary.dataset==name].eval('test_rows/train_rows').mean()
        for first,second in [('A','B'),('B','C'),('C','D')]:
            difference=wide[first]-wide[second]
            contrasts.append(dict(dataset=name,contrast=f'{first} vs {second}',
                                  relative_improvement_percent=float(100*difference.mean()/wide[first].mean()),
                                  **corrected_interval(difference,float(ratio))))
    effects=pd.DataFrame(contrasts);effects.to_csv(out/'paired-effects.csv',index=False)
    pd.DataFrame([{k:r[k] for k in ['dataset','fold','kind','configurations','fits','seconds','best_inner_score']} for r in tuning]).to_csv(out/'tuning-budget.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    datasets=m['config']['datasets']
    fig,axes=plt.subplots(1,3,figsize=(10,6.8))
    for ax,name in zip(axes,datasets):
        part=effects[effects.dataset==name]
        x=np.arange(len(part));means=part.mean_difference.to_numpy()
        ax.errorbar(x,means,yerr=np.vstack([means-part.ci_low,part.ci_high-means]),fmt='o',capsize=4,color='#0072B2')
        ax.axhline(0,color='gray',linewidth=.7);ax.set_xticks(x,part.contrast,rotation=20);ax.set_title(name)
        ax.set_ylabel('Paired loss reduction (second model)')
    fig.tight_layout();fig.savefig(out/'paired-effects.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,6.8))
    for ax,name in zip(axes,datasets):
        for method in ORDER[:6]:
            p=primary[(primary.dataset==name)&(primary.method==method)]
            ax.scatter(p.fit_seconds.mean(),p.primary.mean(),label=method,color=COLORS[method])
        for variant,p in raw[(raw.dataset==name)&raw.variant.str.contains('-t')].groupby('variant'):
            ax.scatter(p.fit_seconds.mean(),p.primary.mean(),marker='x',color=COLORS[variant.split('-')[0]],alpha=.6)
        ax.set_xscale('log');ax.set_title(name);ax.set_xlabel('Mean fit wall time (s)');ax.set_ylabel('Outer primary loss')
    axes[0].legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(out/'runtime.pdf');plt.close(fig)
    for sweep,prefix,parameter,filename in [('C','C-b','Pool size B','pool-response'),('D','D-a','Gain fraction alpha','alpha-response')]:
        fig,axes=plt.subplots(1,3,figsize=(10,6.8))
        for ax,name in zip(axes,datasets):
            part=raw[(raw.dataset==name)&raw.variant.str.startswith(prefix)].copy()
            part['value']=part.variant.str.removeprefix(prefix).astype(float)
            vals=part.groupby('value').agg(test=('primary','mean'),train=('train_primary','mean'))
            ax.plot(vals.index,vals.test,'o-',label='Outer loss');ax.plot(vals.index,vals.train,'s--',label='Training loss')
            ax.set_title(name);ax.set_xlabel(parameter);ax.set_ylabel('Primary loss')
        axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{filename}.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,6.8))
    for ax,name in zip(axes,datasets):
        for method in ['A','B','C','D']:
            part=curves[(curves.dataset==name)&(curves.method==method)].groupby('round').primary.mean()
            ax.plot(part.index,part.values,'o-',label=method,color=COLORS[method])
        ax.set_title(name);ax.set_xlabel('Retained rounds');ax.set_ylabel('Outer primary loss')
    axes[0].legend();fig.tight_layout();fig.savefig(out/'learning-curves.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,6.8))
    for ax,name in zip(axes,datasets):
        for method in ['D','D-cosine','D-pearson']:
            part=diag[(diag.dataset==name)&(diag.method==method)].groupby('round').redundancy_change_same_pool.mean()
            ax.plot(part.index,part.values,label=method,color=COLORS[method],alpha=.85)
        ax.axhline(0,color='gray',linewidth=.7);ax.set_title(name);ax.set_xlabel('Round');ax.set_ylabel('Redundancy relative to gain winner')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'redundancy.pdf');plt.close(fig)
    tex=[]
    for name in datasets:
        rows=[]
        for method in ORDER[:6]:
            r=summary[(summary.dataset==name)&(summary.method==method)].iloc[0]
            rows.append([method,f'{r.mean_primary:.5f}',f'{r.mean_within_fold_seed_sd:.5f}',f'{r.mean_fit_seconds:.3f}',f'{r.mean_retained_trees:.1f}'])
        tex.append(table(['Method','Primary loss','Seed SD','Fit seconds','Trees'],rows,
            f'{name.capitalize()}: outer performance, mean within-fold seed standard deviation, fit time, and retained trees. C and D are selected inside each outer training partition.',f'tab:{name}'))
    effect_rows=[[r.dataset,r.contrast,f'{r.mean_difference:.5f}',f'[{r.ci_low:.5f}, {r.ci_high:.5f}]',f'{r.relative_improvement_percent:.2f}'] for r in effects.itertuples()]
    tex.append(table(['Dataset','Contrast','Reduction',r'Approximate 95\% interval',r'Relative \%'],effect_rows,
        'Paired primary-loss reduction of the second method relative to the first. Intervals apply the approximate resampling correction to seed-averaged fold differences.', 'tab:effects'))
    extra_rows=[]
    for name in datasets:
        for method in ['D','D-cosine','D-pearson']:
            r=summary[(summary.dataset==name)&(summary.method==method)].iloc[0]
            d=diag[(diag.dataset==name)&(diag.method==method)]
            extra_rows.append([name,method,f'{r.mean_primary:.5f}',f'{d.gain_ratio.mean():.4f}',f'{d.redundancy_change_same_pool.mean():.4f}'])
    tex.append(table(['Dataset','Rule','Primary loss','Gain ratio','Redundancy change'],extra_rows,
        'Redundancy-rule comparison at the same selected pool and gain fraction. Redundancy changes are relative to the gain winner in each rule\'s own current pool and use that rule\'s metric.', 'tab:redundancy'))
    (out/'results.tex').write_text('\n\n'.join(tex)+'\n')
    completion=dict(result_units=len(raw),inner_fits=sum(r['fits'] for r in tuning),
                    inner_tuning_seconds=sum(r['seconds'] for r in tuning),
                    final_fit_seconds=float(raw.fit_seconds.sum()),smoke=m['config']['smoke'],
                    manifest_sha256=sha256(run/'manifest.json'),source=m['source'],
                    all_gain_floors_valid=bool((diag[diag.method.str.startswith('D')].gain_ratio>=min(m['config']['gain_fractions'])-1e-12).all()))
    atomic_json(out/'analysis-manifest.json',completion)
    print(json.dumps(completion,indent=2))


def report_supplement(run):
    """Contextual tables only. Primary A/B/C/D contrasts stay in the frozen pilot report."""
    run=Path(run)
    if json.loads((run/'status.json').read_text())['state']!='complete':
        raise ValueError('Cannot report a partial supplement')
    rows=[]
    for path in sorted(run.glob('*/*/*.json')):
        if path.name in ('manifest.json','status.json'):continue
        record=json.loads(path.read_text())
        metric='log_loss' if 'log_loss' in record['metrics'] else 'rmse'
        rows.append(dict(dataset=path.parents[1].name,fold=int(path.parent.name.split('-')[1]),seed=record['seed'],
            method=record['kind'],primary=record['metrics'][metric],fit_seconds=record['fit_seconds'],
            retained_trees=record['retained_trees'],stop_reason=record['stop_reason'],
            reference_primary=record['reference_primary'],test_rows=record['test_rows'],train_rows=record['train_rows']))
    frame=pd.DataFrame(rows)
    if frame.empty:raise ValueError('Supplement has no result rows')
    out=run/'summary';out.mkdir(exist_ok=True)
    frame.to_csv(out/'results.csv',index=False)
    summaries=[];contrasts=[]
    for (name,method),part in frame.groupby(['dataset','method']):
        summaries.append(dict(dataset=name,method=method,mean_primary=float(part.primary.mean()),
            mean_fit_seconds=float(part.fit_seconds.mean()),mean_retained_trees=float(part.retained_trees.mean()),
            round_caps=int((part.stop_reason=='round_cap').sum())))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'performance.csv',index=False)
    foldmeans=frame.groupby(['dataset','method','fold'],as_index=False).agg(primary=('primary','mean'),fit_seconds=('fit_seconds','mean'))
    reference=frame.groupby(['dataset','fold'],as_index=False).reference_primary.mean()
    for name in frame.dataset.unique():
        wide=foldmeans[foldmeans.dataset==name].pivot(index='fold',columns='method',values='primary')
        ref=reference[reference.dataset==name].set_index('fold').reference_primary
        ratio=frame[frame.dataset==name].eval('test_rows/train_rows').mean()
        for method in wide.columns:
            difference=ref-wide[method]
            contrasts.append(dict(dataset=name,contrast=f'C vs {method}',
                relative_improvement_percent=float(100*difference.mean()/ref.mean()),
                **corrected_interval(difference,float(ratio))))
    effects=pd.DataFrame(contrasts);effects.to_csv(out/'paired-effects.csv',index=False)
    tex=[]
    for name in frame.dataset.unique():
        body=[]
        for method in summary[summary.dataset==name].method:
            r=summary[(summary.dataset==name)&(summary.method==method)].iloc[0]
            body.append([method,f'{r.mean_primary:.5f}',f'{r.mean_fit_seconds:.3f}',f'{r.mean_retained_trees:.1f}',int(r.round_caps)])
        tex.append(table(['Method','Primary loss','Fit seconds','Trees','Round caps'],body,
            f'{name.capitalize()}: supplementary contextual fits. matched-A stops near the selected C wall time. LGBM is a 200-round GOSS fit with the native hyperparameter mapping. Round caps count fits that exhausted the round limit before the time target.',
            f'tab:supp-{name}'))
    effect_rows=[[r.dataset,r.contrast,f'{r.mean_difference:.5f}',f'[{r.ci_low:.5f}, {r.ci_high:.5f}]',f'{r.relative_improvement_percent:.2f}'] for r in effects.itertuples()]
    tex.append(table(['Dataset','Contrast','Reduction',r'Approximate 95\% interval',r'Relative \%'],effect_rows,
        'Paired primary-loss reduction of the supplementary method relative to selected C on the same fold. Positive values mean the supplementary fit has lower loss. These contrasts are contextual and are not the frozen primary contrasts.',
        'tab:supp-effects'))
    (out/'results.tex').write_text('\n\n'.join(tex)+'\n')
    print(json.dumps(dict(rows=len(frame),round_caps=int((frame.stop_reason=='round_cap').sum())),indent=2))
