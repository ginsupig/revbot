import numpy as np
import pandas as pd
import pytest
from research.audit_walkforward import folds, select, summarize
from research.audit_reversion import prepare


def test_windows_are_ordered_nonoverlapping_and_train_strictly_before_test():
    windows=list(folds())
    assert len(windows)==5
    for i,(start,cut,end) in enumerate(windows):
        assert start < cut < end
        assert pd.Timestamp(cut)-pd.DateOffset(months=6)==pd.Timestamp(start)
        if i:
            assert windows[i-1][2]==cut


def test_selector_abstains_on_weak_or_thin_training():
    training={"thin":dict(trades=3,return_pct=10),"loss":dict(trades=100,return_pct=-1)}
    assert select(training,True) is None
    assert select(training,False)=="thin"
    training["eligible"]=dict(trades=30,return_pct=.1)
    assert select(training,True)=="eligible"


def test_aggregate_pf_is_pooled_not_average_and_initial_loss_counts():
    m=summarize([100.,90.,110.],[-10.,20.])
    assert m["profit_factor"]==2
    assert m["max_drawdown_pct"]==pytest.approx(-10)
    assert m["return_pct"]==pytest.approx(10)


def test_precomputed_training_features_and_signals_do_not_depend_on_future():
    rng=np.random.default_rng(7)
    c=100+np.cumsum(rng.normal(0,.15,320))
    df=pd.DataFrame(dict(date=pd.date_range("2025-01-02 14:30",periods=320,freq="5min",tz="UTC"),
                         open=c,high=c+.2,low=c-.2,close=c,volume=1e6))
    # Use several real sessions so filtering still leaves enough warm-up rows.
    df["date"]=pd.DatetimeIndex([pd.Timestamp("2025-01-02 14:30",tz="UTC")+
                               pd.Timedelta(days=i//78,minutes=5*(i%78)) for i in range(320)])
    full,fd=prepare(df,{})
    prefix,pd_=prepare(df.iloc[:240],{})
    pd.testing.assert_frame_equal(full.iloc[:240],prefix)
    assert {i:d.to_dict() for i,d in fd.items() if i<239}=={i:d.to_dict() for i,d in pd_.items()}
