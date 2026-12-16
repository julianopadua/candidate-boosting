import json
import numpy as np
import pytest
from candidate_boosting.study import (atomic_json, digest, metrics, budget,
                                     verify_run, source_identity, evaluate)


def test_metric_fixtures():
    result=metrics(np.array([0,1]),np.array([.25,.75]),True)
    assert result['log_loss']==pytest.approx(-np.log(.75))
    assert result['brier']==pytest.approx(.0625)
    assert result['roc_auc']==1 and result['average_precision']==1
    result=metrics(np.array([1.,3.]),np.array([2.,2.]),False)
    assert result['rmse']==1 and result['mae']==1 and result['r2']==0


def test_identity_mismatch_rejects_resume(tmp_path):
    atomic_json(tmp_path/'manifest.json',{'source':{'changed':'hash'}})
    atomic_json(tmp_path/'splits.json',{})
    with pytest.raises(ValueError,match='Source identity'):verify_run(tmp_path)


def test_atomic_json_and_budget_failure_recovery(tmp_path):
    atomic_json(tmp_path/'unit.json',{'answer':42})
    assert json.loads((tmp_path/'unit.json').read_text())['answer']==42
    with pytest.raises(RuntimeError):
        with budget(tmp_path,60):raise RuntimeError('simulated interruption')
    state=json.loads((tmp_path/'budget.json').read_text())
    assert state['active_since'] is None and state['used_seconds']>=0
    with budget(tmp_path,60):pass
    with pytest.raises(TimeoutError):
        with budget(tmp_path,0):pass


def test_completed_unit_is_reused_and_tampering_rejected(tmp_path):
    import pandas as pd
    from candidate_boosting.study import read_config, EXPERIMENT
    config=read_config(EXPERIMENT/'config/smoke.yaml')
    X=pd.DataFrame({'x':np.arange(40.),'z':np.tile([0.,1.],20)});y=np.tile([0,1],20)
    path=tmp_path/'A-s11.json'
    args=(path,'A',X.iloc[:30],y[:30],X.iloc[30:],y[30:],np.arange(30,40),True,config,{'max_depth':2},11,{})
    first=evaluate(*args)
    assert evaluate(*args)==first
    path.with_suffix('.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact'):evaluate(*args)
