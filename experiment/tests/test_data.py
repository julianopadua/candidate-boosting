import numpy as np
import pandas as pd
from candidate_boosting.data import duplicate_groups, make_splits, preprocessing


def test_duplicates_never_cross_and_splits_reproduce():
    X=pd.DataFrame({"x":np.repeat(np.arange(20),2)})
    y=np.tile([0,1],20);g=duplicate_groups(X)
    a=make_splits(X,y,g,True,5,12);b=make_splits(X,y,g,True,5,12)
    for (train,test),(train2,test2) in zip(a,b):
        assert not set(g[train])&set(g[test])
        np.testing.assert_array_equal(test,test2)


def test_preprocessing_fits_training_only():
    train=pd.DataFrame({"x":[1.,3.,np.nan],"category":["a","b",np.nan]})
    test=pd.DataFrame({"x":[1000.,np.nan],"category":["unseen","a"]})
    p=preprocessing(train).fit(train)
    out=p.transform(test)
    assert out.dtype==np.float32
    assert out[1,0]==2.
    encoder=p.named_steps['columns'].named_transformers_['categorical'].named_steps['encode']
    assert 'unseen' not in encoder.categories_[0]
