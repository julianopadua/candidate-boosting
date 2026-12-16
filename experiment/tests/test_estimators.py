import json
import numpy as np
import pytest
import xgboost as xgb
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import GridSearchCV

from candidate_boosting.estimators import (CandidateBoostingClassifier as CBC,
    CandidateBoostingRegressor as CBR, continue_once, candidate_seed)
from candidate_boosting.native import MeanXGBClassifier
from candidate_boosting.selection import derivatives, loss, redundancy, select


@pytest.fixture
def xy():
    return make_classification(n_samples=120, n_features=8, n_informative=5, random_state=8)


@pytest.mark.parametrize("classification", [False, True])
def test_derivatives(classification):
    y = np.array([0., 1., 0.])
    f = np.array([-0.3, 1.1, 0.7])
    g,h = derivatives(y,f,classification)
    step = 1e-4
    for i in range(len(y)):
        shift = np.eye(len(y))[i]*step
        numeric_g = (loss(y,f+shift,classification)-loss(y,f-shift,classification))/(2*step)*len(y)
        numeric_h = (loss(y,f+shift,classification)-2*loss(y,f,classification)+loss(y,f-shift,classification))/step**2*len(y)
        assert numeric_g == pytest.approx(g[i], abs=1e-7)
        assert numeric_h == pytest.approx(h[i], abs=1e-6)


def test_parent_and_unique_candidates(xy):
    X,y=xy
    d=xgb.DMatrix(X,label=y,nthread=1)
    p=dict(objective="binary:logistic",base_score=0.5,tree_method="hist",max_depth=2,nthread=1,subsample=0.7,colsample_bytree=0.7)
    parent=xgb.train(p,d,num_boost_round=3)
    original=parent.get_dump()
    alternatives=[]
    for b in range(4):
        c=continue_once(parent,d,p,3,candidate_seed(8,3,b))
        assert c.num_boosted_rounds()==4
        assert c.get_dump()[:-1]==original
        alternatives.append(c.get_dump()[-1])
    assert len(set(alternatives)) > 1
    assert parent.get_dump()==original


def test_reproducibility_clone_grid_and_shapes(xy):
    X,y=xy
    m=CBC(n_estimators=6,n_candidates=3,selection="diversity",random_state=4,n_jobs=1)
    a=m.fit(X,y);b=clone(m).fit(X,y)
    np.testing.assert_array_equal(a.predict_proba(X),b.predict_proba(X))
    assert a.predict_proba(X).shape==(len(X),2)
    np.testing.assert_allclose(a.predict_proba(X).sum(axis=1),1)
    assert a.booster_.num_boosted_rounds()==a.n_estimators_
    assert a.n_estimators_<=6
    for row in a.diagnostics_:
        if row['accepted']:
            assert row['selected_gain']>=m.gain_fraction*row['best_gain']
    tuned=GridSearchCV(clone(m),{"gain_fraction":[0.8,1.]},cv=2,scoring="neg_log_loss",error_score="raise").fit(X,y)
    assert tuned.best_estimator_.get_params()["gain_fraction"] in [0.8,1.]


def test_one_candidate_matches_declared_repetition(xy):
    X,y=xy
    m=CBC(n_estimators=6,random_state=3,n_jobs=1).fit(X,y)
    d=xgb.DMatrix(np.asarray(X,dtype=np.float32),label=y,nthread=1)
    b=xgb.train(m.training_params_,d,num_boost_round=0)
    for t in range(m.n_estimators_):
        b=continue_once(b,d,m.training_params_,t,candidate_seed(3,t,0))
    np.testing.assert_array_equal(m.decision_function(X),b.predict(d,output_margin=True))


def test_native_deterministic_equivalence_and_native_search(xy):
    X,y=xy
    m=CBC(n_estimators=5,subsample=1.,colsample_bytree=1.,random_state=12,n_jobs=1).fit(X,y)
    d=xgb.DMatrix(np.asarray(X,dtype=np.float32),label=y,nthread=1)
    native=xgb.train(m.training_params_,d,num_boost_round=m.n_estimators_)
    np.testing.assert_allclose(m.decision_function(X),native.predict(d,output_margin=True),atol=1e-7)
    grid=GridSearchCV(MeanXGBClassifier(n_estimators=3,n_jobs=1),{"max_depth":[2,3]},cv=2,scoring="neg_log_loss",error_score="raise").fit(X,y)
    assert grid.best_estimator_.base_score==pytest.approx(y.mean())


def test_selection_edges():
    assert select([0.,-1.],[0.,0.],.9,True) is None
    assert select([1.,.91,.8],[1.,.1,0.],.9,True)==1
    assert select([1.,1.],[.3,.3],1.,True)==0
    assert select([1.,.8],[0.,0.],1.,False)==0
    with pytest.raises(FloatingPointError):select([np.nan],[0.])
    assert redundancy(np.ones(4),[np.ones(4)],np.ones(4),"pearson")==1
    assert redundancy(np.arange(4.),[np.zeros(4)],np.ones(4),"cosine")==0
    assert redundancy(np.arange(4.),[np.arange(4.)],np.ones(4),"hessian")==pytest.approx(1.)


def test_regression_and_reload(tmp_path):
    X,y=make_regression(n_samples=80,n_features=4,random_state=9)
    m=CBR(n_estimators=5,n_candidates=2,random_state=8,n_jobs=1).fit(X,y)
    p=tmp_path/'model.ubj';m.save_model(p)
    np.testing.assert_array_equal(m.predict(X),CBR.load_model(p).predict(X))
    assert m.predict(X).shape==y.shape


def test_labels_and_reload(xy,tmp_path):
    X,y=xy;y=np.where(y,"positive","negative")
    m=CBC(n_estimators=3,n_jobs=1,random_state=1).fit(X,y)
    p=tmp_path/'model.ubj';m.save_model(p)
    np.testing.assert_array_equal(m.predict(X),CBC.load_model(p).predict(X))
    assert set(m.predict(X))<=set(y)


def test_stopping_and_invalid_randomization():
    X=np.ones((10,2));y=np.ones(10)
    m=CBR(n_estimators=5,n_jobs=1,random_state=1).fit(X,y)
    assert m.n_estimators_==0 and m.stop_reason_=="no_positive_gain"
    np.testing.assert_allclose(m.predict(X),y)
    with pytest.raises(ValueError):CBR(n_candidates=2,subsample=1,colsample_bytree=1).fit(X,y)


def test_wall_clock_stops_after_one_round(xy):
    from time import perf_counter
    from candidate_boosting.native import WallClockStop
    X,y=xy
    model=MeanXGBClassifier(n_estimators=30,max_depth=2,n_jobs=1,random_state=1)
    model.fit(X,y,callbacks=[WallClockStop(perf_counter()-1)])
    assert model.get_booster().num_boosted_rounds()==1


def test_lightgbm_goss_fit(xy):
    import lightgbm as lgb
    X,y=xy
    model=lgb.LGBMClassifier(n_estimators=8,max_depth=2,num_leaves=4,data_sample_strategy="goss",
                             n_jobs=1,random_state=1,verbose=-1)
    model.fit(X,y)
    probability=model.predict_proba(X)
    assert probability.shape==(len(X),2)
    assert model.booster_.num_trees()==8


def test_candidate_scoring_has_training_rows_only(xy,monkeypatch):
    import candidate_boosting.estimators as module
    X,y=xy
    seen=[]
    original=module.redundancy
    def spy(update,history,hessian,metric):
        seen.append(len(update))
        assert all(len(row)==80 for row in history)
        return original(update,history,hessian,metric)
    monkeypatch.setattr(module,"redundancy",spy)
    m=CBC(n_estimators=3,n_candidates=2,n_jobs=1,random_state=1).fit(X[:80],y[:80])
    assert set(seen)=={80}
    snapshot=json.dumps(m.diagnostics_)
    m.predict_proba(X[80:])
    assert json.dumps(m.diagnostics_)==snapshot
