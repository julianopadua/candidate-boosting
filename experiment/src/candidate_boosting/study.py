"""CLI for a frozen, resumable nested evaluation. Outer scores never choose models."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import time
import traceback

import numpy as np
import psutil
import xgboost as xgb
import yaml
from scipy.special import expit
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score,
                            f1_score, brier_score_loss, mean_absolute_error, r2_score)
from threadpoolctl import threadpool_limits

from .data import load_dataset, make_splits, preprocessing, sha256
from .estimators import CandidateBoostingClassifier, CandidateBoostingRegressor, count_leaves, candidate_seed
from .native import MeanXGBClassifier, MeanXGBRegressor
from .selection import loss

EXPERIMENT = Path(__file__).resolve().parents[2]
if (EXPERIMENT.parent / "PROJECT.yaml").exists():
    ROOT = EXPERIMENT.parents[2]
    BUILD = ROOT / "build/paper-002"
else:
    ROOT = EXPERIMENT.parent
    BUILD = ROOT / "build"
RUNTIME_FILES = ["data.py", "estimators.py", "native.py", "selection.py", "study.py"]


def _git_info(root):
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            )
        )
        return revision, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None


def json_default(x):
    if isinstance(x, np.ndarray):return x.tolist()
    if isinstance(x, np.generic):return x.item()
    if isinstance(x, Path):return str(x)
    raise TypeError(type(x).__name__)


def encode(x):
    return json.dumps(x, sort_keys=True, indent=2, default=json_default, allow_nan=False)+"\n"


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(encode(value));temp.replace(path)


def source_identity():
    folder=Path(__file__).parent
    paths=[folder/name for name in RUNTIME_FILES]+[EXPERIMENT/"pyproject.toml",EXPERIMENT/"uv.lock"]
    return {str(p.relative_to(EXPERIMENT)):sha256(p) for p in paths}


def metrics(y, prediction, classification, margin=None):
    if classification:
        p=np.asarray(prediction,dtype=float)
        p=np.clip(p,1e-15,1-1e-15)
        ll=loss(y,margin,True) if margin is not None else float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p)))
        return dict(log_loss=ll,roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),
                    balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)),f1=float(f1_score(y,p>=.5,zero_division=0)),
                    brier=float(brier_score_loss(y,p)))
    return dict(rmse=float(np.sqrt(np.mean((y-prediction)**2))),mae=float(mean_absolute_error(y,prediction)),r2=float(r2_score(y,prediction)))


def estimator(kind, classification, config, base, seed, extra=None, diagnostics=False, rounds=None):
    params=dict(n_estimators=rounds or config["n_estimators"],n_jobs=config["n_jobs"],
                subsample=config["subsample"],colsample_bytree=config["colsample_bytree"],
                random_state=seed,reg_alpha=0.,gamma=0.,max_bin=256,**base)
    if kind in ("A","DART"):
        cls=MeanXGBClassifier if classification else MeanXGBRegressor
        return cls(**params,tree_method="hist",device="cpu",booster="dart" if kind=="DART" else "gbtree",
                   **(extra or {}))
    cls=CandidateBoostingClassifier if classification else CandidateBoostingRegressor
    return cls(**params,record_diagnostics=diagnostics,history_window=config["history_window"],**(extra or {}))


def pipeline(kind,X,classification,config,base,seed,extra=None,diagnostics=False,rounds=None):
    return Pipeline([("preprocess",preprocessing(X)),
                     ("model",estimator(kind,classification,config,base,seed,extra,diagnostics,rounds))])


def read_config(path):
    return yaml.safe_load(Path(path).read_text())


def data_for(config,name):
    X,y,groups,manifest=load_dataset(name,BUILD)
    if config["smoke"]:
        # This is a plumbing test, never scientific evidence. Deterministic subset only.
        n=min(240,len(X));X=X.iloc[:n].reset_index(drop=True);y=y[:n];groups=groups[:n]
    return X,y,groups,manifest


def timing(config,output):
    measurements=[]
    base=dict(max_depth=4,learning_rate=.1,min_child_weight=1.,reg_lambda=1.)
    for name in config["datasets"]:
        X,y,g,_=data_for(config,name);classification=name!="wine"
        tr,_=make_splits(X,y,g,classification,config["outer_folds"],config["split_seed"])[0]
        for kind,extra in [("A",{}),("C",{"n_candidates":8}),
                           ("D",{"n_candidates":8,"selection":"diversity"}),("DART",{"rate_drop":.3})]:
            model=pipeline(kind,X,classification,config,base,config["tuning_seed"],extra,True)
            start=time.perf_counter();model.fit(X.iloc[tr],y[tr]);elapsed=time.perf_counter()-start
            measurements.append(dict(dataset=name,kind=kind,seconds=elapsed,training_rows=len(tr)))
            print(f"timing {name} {kind}: {elapsed:.2f}s",flush=True)
            atomic_json(output,{"config":config,"source":source_identity(),"measurements":measurements,"complete":False})
    atomic_json(output,{"config":config,"source":source_identity(),"measurements":measurements,"complete":True})


def estimate_seconds(config,measurements,original_rounds):
    total=0.
    round_ratio=config["n_estimators"]/original_rounds
    for name in config["datasets"]:
        t={r["kind"]:r["seconds"]*round_ratio for r in measurements if r["dataset"]==name}
        # Conservative upper forecast: inner folds cost as much as outer fits;
        # all D configurations use the largest pool, plus a 50% uncertainty allowance.
        base_count=len(list(ParameterGrid(config["base_grid"])))
        inner=config["inner_folds"]*(base_count*t["A"]+sum(config["candidate_grid"])/8*t["C"]+
                                      len(config["gain_fractions"])*t["D"]+len(config["dropout_grid"])*t["DART"])
        final=(5*t["A"]+t["C"]/8+sum(config["candidate_grid"])/8*t["C"]+
               (len(config["gain_fractions"])+2)*t["D"]+t["DART"])
        # DART revisits older trees; use quadratic extrapolation for extended runs.
        final+=sum(t["A"]*r/config["n_estimators"]+t["DART"]*(r/config["n_estimators"])**2 for r in config["extended_rounds"])
        total+=config["outer_folds"]*(inner+len(config["final_seeds"][name])*final)
    return 1.5*total


def freeze(config_path,timing_path,run):
    original=read_config(config_path);config=deepcopy(original);decisions=[]
    if config["smoke"]:
        forecast=None
    else:
        observed=json.loads(Path(timing_path).read_text())
        if not observed["complete"] or observed["config"]!=original or observed["source"]!=source_identity():
            raise ValueError("Timing pilot does not match the current protocol/source")
        for stage in range(5):
            forecast=estimate_seconds(config,observed["measurements"],original["n_estimators"])
            if forecast<=config["matrix_budget_hours"]*3600:break
            if stage==0:config["extended_rounds"]=[];decisions.append("remove extended checkpoints")
            elif stage==1:config["base_grid"]["reg_lambda"]=[1.];decisions.append("eight conventional configurations")
            elif stage==2:
                config["final_seeds"]={k:v[:3] for k,v in config["final_seeds"].items()};decisions.append("three final seeds for every dataset")
            elif stage==3:config["n_estimators"]=100;decisions.append("100 common boosting rounds")
            else:raise RuntimeError(f"Reduced matrix forecast {forecast/3600:.1f}h exceeds budget; do not launch")
    inputs={};splits={}
    for name in config["datasets"]:
        X,y,g,m=data_for(config,name);inputs[name]=m
        outer=make_splits(X,y,g,name!="wine",config["outer_folds"],config["split_seed"])
        splits[name]=[]
        for fold,(train,test) in enumerate(outer):
            inner=make_splits(X.iloc[train],y[train],g[train],name!="wine",config["inner_folds"],config["split_seed"]+fold+1)
            splits[name].append(dict(train=train,test=test,inner=[dict(train=a,test=b) for a,b in inner]))
    versions={p:importlib.metadata.version(p) for p in ["xgboost","scikit-learn","numpy","scipy","pandas","matplotlib","psutil"]}
    code_revision,dirty_worktree=_git_info(ROOT)
    manifest=dict(created_at=datetime.now(timezone.utc).isoformat(),config=config,config_sha256=digest(config),
                  original_config_sha256=digest(original),source=source_identity(),inputs=inputs,
                  code_revision=code_revision,dirty_worktree=dirty_worktree,
                  platform=platform.platform(),machine=platform.machine(),cpu_count=os.cpu_count(),
                  physical_memory_bytes=psutil.virtual_memory().total,python=platform.python_version(),versions=versions,
                  reductions=decisions,forecast_seconds=forecast,split_sha256=digest(splits),timing_file=str(timing_path))
    run=Path(run)
    if (run/"manifest.json").exists():raise FileExistsError("A frozen run already exists; use run to resume it")
    run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/"manifest.json",manifest);atomic_json(run/"splits.json",splits)
    for rel in manifest["source"]:
        dest=run/"source"/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((EXPERIMENT/rel).read_bytes())
    print(encode({"run":run,"forecast_hours":forecast/3600 if forecast else None,"reductions":decisions}),flush=True)


def verify_run(run):
    run=Path(run);m=json.loads((run/"manifest.json").read_text());s=json.loads((run/"splits.json").read_text())
    if m["source"]!=source_identity():raise ValueError("Source identity changed; cannot resume this frozen run")
    if digest(m["config"])!=m["config_sha256"] or digest(s)!=m["split_sha256"]:raise ValueError("Frozen configuration/splits changed")
    for name,original in m["inputs"].items():
        if data_for(m["config"],name)[3]!=original:raise ValueError("Dataset identity changed")
    for name,version in m["versions"].items():
        if importlib.metadata.version(name)!=version:raise ValueError(f"Dependency changed: {name}")
    return m,s


@contextmanager
def budget(run,limit):
    path=run/"budget.json"
    old=json.loads(path.read_text()) if path.exists() else {"used_seconds":0.}
    if old.get("active_since"):
        old["used_seconds"]+=max(0.,time.time()-old["active_since"])
    remaining=limit-old["used_seconds"]
    if remaining<=0:raise TimeoutError("Frozen matrix wall-time budget exhausted")
    started=time.time();atomic_json(path,{"used_seconds":old["used_seconds"],"active_since":started})
    def timeout(signum,frame):raise TimeoutError("Frozen matrix wall-time budget exhausted")
    previous=signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        atomic_json(path,{"used_seconds":old["used_seconds"]+time.time()-started,"active_since":None})


def tune(path,kind,X,y,classification,config,base,inner,grid,extra=None):
    if path.exists():return json.loads(path.read_text())
    start=time.perf_counter()
    search=GridSearchCV(pipeline(kind,X,classification,config,base,config["tuning_seed"],extra),
                       {"model__"+k:v for k,v in grid.items()},
                       scoring="neg_log_loss" if classification else "neg_root_mean_squared_error",
                       cv=inner,n_jobs=1,refit=False,error_score="raise",return_train_score=True)
    search.fit(X,y)
    result=dict(kind=kind,best_params={k.removeprefix("model__"):v for k,v in search.best_params_.items()},
                best_inner_score=float(search.best_score_),configurations=len(search.cv_results_["params"]),
                fits=len(search.cv_results_["params"])*len(inner),seconds=time.perf_counter()-start,
                scores=[dict(params=p,mean_validation=float(v),mean_training=float(t)) for p,v,t in
                    zip(search.cv_results_["params"],search.cv_results_["mean_test_score"],search.cv_results_["mean_train_score"])])
    atomic_json(path,result);return result


def evaluate(path,kind,Xtrain,ytrain,Xtest,ytest,test_indices,classification,config,base,seed,extra,rounds=None):
    prediction_path=path.with_suffix(".npz")
    if path.exists():
        old=json.loads(path.read_text())
        if not prediction_path.exists() or sha256(prediction_path)!=old["prediction_sha256"]:
            raise ValueError("Completed task prediction artifact is missing or changed")
        return old
    started=time.perf_counter()
    model=pipeline("A" if kind=="AVG" else kind,Xtrain,classification,config,base,seed,extra,True,rounds)
    members=[]
    if kind=="AVG":
        for j in range(4):
            m=pipeline("A",Xtrain,classification,config,base,candidate_seed(seed,0,j))
            m.fit(Xtrain,ytrain);members.append(m)
        model=members[0]
    else:model.fit(Xtrain,ytrain);members=[model]
    fit_seconds=time.perf_counter()-started
    prediction_started=time.perf_counter()
    transformed=model.named_steps["preprocess"].transform(Xtest)
    core=model.named_steps["model"]
    dm=xgb.DMatrix(transformed,nthread=config["n_jobs"])
    boosters=[p.named_steps["model"].get_booster() if kind in ("A","DART","AVG") else p.named_steps["model"].booster_ for p in members]
    margins=[b.predict(dm,output_margin=True) for b in boosters]
    prediction=np.mean([expit(m) if classification else m for m in margins],axis=0)
    prediction_seconds=time.perf_counter()-prediction_started
    scores=metrics(ytest,prediction,classification,margins[0] if classification and len(members)==1 else None)
    train_matrix=xgb.DMatrix(model.named_steps["preprocess"].transform(Xtrain),nthread=config["n_jobs"])
    train_margins=[b.predict(train_matrix,output_margin=True) for b in boosters]
    train_prediction=np.mean([expit(m) if classification else m for m in train_margins],axis=0)
    train_scores=metrics(ytrain,train_prediction,classification,train_margins[0] if classification and len(members)==1 else None)
    curves=[];saved={"test_indices":np.asarray(test_indices),"target":ytest,"prediction":prediction}
    retained=sum(b.num_boosted_rounds() for b in boosters)
    if kind not in ("AVG","DART"):
        max_round=boosters[0].num_boosted_rounds()
        checkpoints=sorted(set([max(1,config['n_estimators']//4),max(1,config['n_estimators']//2),config['n_estimators']]))
        for n in checkpoints:
            if n>max_round:continue
            margin=boosters[0].predict(dm,output_margin=True,iteration_range=(0,n))
            pred=expit(margin) if classification else margin
            saved[f"prediction_round_{n}"]=pred
            curves.append(dict(round=n,elapsed=core.round_times_[n-1],**metrics(ytest,pred,classification,margin if classification else None)))
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=prediction_path.with_suffix(".tmp")
    with temporary.open("wb") as stream:np.savez_compressed(stream,**saved)
    temporary.replace(prediction_path)
    result=dict(kind=kind,seed=seed,base=base,extra=extra,requested_rounds=rounds or config["n_estimators"],
                metrics=scores,training_metrics=train_scores,fit_seconds=fit_seconds,prediction_seconds=prediction_seconds,
                train_rows=len(ytrain),test_rows=len(ytest),retained_trees=retained,
                constructed_trees=retained if kind in ("A","DART","AVG") else core.n_candidates_constructed_,
                total_leaves=sum(count_leaves(b) for b in boosters),
                process_rss_bytes=psutil.Process().memory_info().rss,
                stop_reason="round_budget" if kind in ("A","DART","AVG") else core.stop_reason_,
                diagnostics=getattr(core,"diagnostics_",[]),curves=curves,prediction_sha256=sha256(prediction_path))
    atomic_json(path,result)
    print(f"{path.stem}: {fit_seconds:.2f}s, primary={scores['log_loss' if classification else 'rmse']:.6f}",flush=True)
    return result


def run_study(run):
    run=Path(run);manifest,splits=verify_run(run);config=manifest["config"]
    lock=run/"RUNNING.lock"
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError("Run lock exists; verify the recorded PID before removing a stale lock")
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        with budget(run,config["matrix_budget_hours"]*3600):
            atomic_json(run/"status.json",{"state":"running","started_at":datetime.now(timezone.utc).isoformat()})
            for name in config["datasets"]:
                X,y,groups,_=data_for(config,name);classification=name!="wine"
                for fold,split in enumerate(splits[name]):
                    folder=run/name/f"fold-{fold}";folder.mkdir(parents=True,exist_ok=True)
                    train,test=np.array(split["train"]),np.array(split["test"])
                    Xt,yt=X.iloc[train],y[train]
                    inner=[(np.array(s['train']),np.array(s['test'])) for s in split['inner']]
                    print(f"{name} fold {fold}: inner tuning",flush=True)
                    a=tune(folder/"tuning-A.json","A",Xt,yt,classification,config,{},inner,config["base_grid"])
                    base=a['best_params']
                    c=tune(folder/"tuning-C.json","C",Xt,yt,classification,config,base,inner,{"n_candidates":config['candidate_grid']})
                    pool=c['best_params']['n_candidates']
                    d=tune(folder/"tuning-D.json","D",Xt,yt,classification,config,base,inner,
                           {"gain_fraction":config['gain_fractions']},{"n_candidates":pool,"selection":"diversity"})
                    alpha=d['best_params']['gain_fraction']
                    dart=tune(folder/"tuning-DART.json","DART",Xt,yt,classification,config,base,inner,{"rate_drop":config['dropout_grid']})
                    variants=[('A','A',{}),('B','B',{'n_candidates':1}),('DART','DART',dart['best_params']),('AVG','AVG',{})]
                    variants += [(f'C-b{b}','C',{'n_candidates':b}) for b in config['candidate_grid']]
                    variants += [(f'D-a{a:g}','D',{'n_candidates':pool,'selection':'diversity','gain_fraction':a}) for a in config['gain_fractions']]
                    variants += [(f'D-{r}','D',{'n_candidates':pool,'selection':'diversity','gain_fraction':alpha,'redundancy':r}) for r in ['cosine','pearson']]
                    atomic_json(folder/'selected.json',dict(base=base,pool=pool,alpha=alpha,C=f'C-b{pool}',D=f'D-a{alpha:g}'))
                    for seed in config['final_seeds'][name]:
                        for label,kind,extra in variants:
                            evaluate(folder/f'{label}-s{seed}.json',kind,Xt,yt,X.iloc[test],y[test],test,classification,config,base,seed,extra)
                        for rounds in config['extended_rounds']:
                            for kind,extra in [('A',{}),('DART',dart['best_params'])]:
                                evaluate(folder/f'{kind}-t{rounds}-s{seed}.json',kind,Xt,yt,X.iloc[test],y[test],test,classification,config,base,seed,extra,rounds)
            atomic_json(run/'status.json',{'state':'complete','finished_at':datetime.now(timezone.utc).isoformat()})
    except BaseException as exc:
        atomic_json(run/'status.json',{'state':'failed','error':str(exc),'traceback':traceback.format_exc(),'at':datetime.now(timezone.utc).isoformat()})
        raise
    finally:lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ['timing','freeze']:
        p=sub.add_parser(command);p.add_argument('--config',default=str(EXPERIMENT/'config/pilot.yaml'))
        p.add_argument('--timing',default=str(BUILD/'timing.json'))
        if command=='freeze':p.add_argument('--run',required=True)
    for command in ['run','report','report-supplement']:
        p=sub.add_parser(command);p.add_argument('--run',required=True)
    supplement=sub.add_parser('supplement')
    supplement.add_argument('--parent',default=str(BUILD/'pilot-01'))
    supplement.add_argument('--run',required=True)
    supplement.add_argument('--max-rounds',type=int,default=20000)
    supplement.add_argument('--lightgbm-rounds',type=int,default=200)
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.command=='timing':timing(read_config(args.config),args.timing)
        elif args.command=='freeze':freeze(args.config,args.timing,args.run)
        elif args.command=='run':run_study(args.run)
        elif args.command=='report':
            from .reporting import report
            report(Path(args.run))
        elif args.command=='supplement':
            from .supplement import run_supplement
            run_supplement(args.parent,args.run,args.max_rounds,args.lightgbm_rounds)
        elif args.command=='report-supplement':
            from .reporting import report_supplement
            report_supplement(Path(args.run))


if __name__=='__main__':main()
