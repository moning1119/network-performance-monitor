import numpy as np
import pandas as pd
import pytest
from monitor.benchmark import make_synthetic, run_benchmark, evaluate
from monitor.detectors import Detector, valid_mask
from monitor.storage import start_run,stop_run,save_sample,fetch_samples,list_runs

def test_baseline_labels_and_time_split():
    d=make_synthetic(42)
    a=d[d.split=='baseline']; b=d[d.split=='test']
    assert len(a)==320 and len(b)==440
    assert a.actual_label.eq(0).all() and a['sample'].max()<b['sample'].min()
    assert int(b.actual_label.sum())>0

def test_deterministic():
    pd.testing.assert_frame_equal(make_synthetic(42),make_synthetic(42))
    assert not make_synthetic(42).equals(make_synthetic(43))

def test_detector_trains_only_clean_baseline():
    base=make_synthetic(42).query("split=='baseline'")
    det=Detector().fit(base)
    assert det.baseline_size==301
    old_thresholds=det.thresholds.copy()
    example=base.iloc[-1:].copy()
    example.loc[:,'rtt_ms']=1000.
    result=det.predict(example)
    assert result.threshold_flag.iloc[0]==1
    assert det.thresholds==old_thresholds

def test_unavailable_is_not_anomaly():
    base=make_synthetic(42).query("split=='baseline'")
    det=Detector().fit(base)
    row=base.iloc[-1:].copy()
    row['probe_status']='ping_unavailable'
    assert pd.isna(det.predict(row).threshold_flag.iloc[0])

def test_warmup_not_scored():
    base=make_synthetic(42).query("split=='baseline'")
    assert valid_mask(base).sum()==301

def test_insufficient_normal_data():
    with pytest.raises(ValueError):
        Detector().fit(make_synthetic().iloc[:20])

def test_metrics_exact():
    m=evaluate([0,0,1,1],[0,1,0,1])
    assert m['precision']==m['recall']==m['f1']==.5
    assert (m['tn'],m['fp'],m['fn'],m['tp'])==(1,1,1,1)

def test_complete_benchmark():
    baseline,test,metrics,scenarios,limits=run_benchmark()
    assert len(test)==440 and len(metrics)==2 and len(scenarios)==10
    for row in metrics.itertuples():
        assert row.tn+row.fp+row.fn+row.tp==440
    assert metrics.f1.between(0,1).all()

def test_storage(tmp_path):
    db=tmp_path/'test.sqlite3'
    start_run('example','localhost','全部介面',3,db)
    save_sample('example',{'timestamp':'2026-01-01T00:00:00','target':'localhost','interface':'全部介面','rtt_ms':None,'loss_pct':5.,'threshold_flag':np.int64(1),'if_score':np.nan},db)
    stop_run('example',db)
    frame=fetch_samples('example',db)
    assert len(frame)==1 and frame.threshold_flag.iloc[0]==1
    assert pd.isna(frame.rtt_ms.iloc[0]) and pd.isna(frame.if_score.iloc[0])
    assert list_runs(db).status.iloc[0]=='stopped'
