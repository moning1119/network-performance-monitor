import time
from datetime import datetime
from pathlib import Path
import pandas as pd
from monitor.jobs import (create_job, get_job, claim_job, request_baseline,
                          request_stop, finish_job, launch_worker, mark_event,list_events)
from monitor.storage import save_sample,fetch_samples
from monitor.worker import fit_frozen_baseline
from monitor.benchmark import make_synthetic
from monitor.detectors import Detector

def test_frozen_cutoff_and_event(tmp_path):
    db=tmp_path/'test.sqlite3'
    run_id=create_job('localhost','全部介面',3,db)
    assert claim_job(run_id,db)
    baseline=make_synthetic(42).query("split=='baseline'").iloc[:100]
    for row in baseline.to_dict('records'):
        save_sample(run_id,row,db)
    cutoff=request_baseline(run_id,db)
    extra=baseline.iloc[-1].to_dict()
    extra['rtt_ms']=10000
    for _ in range(50):
        save_sample(run_id,extra,db)
    learned=fit_frozen_baseline(run_id,cutoff,db)
    expected=Detector().fit(baseline)
    assert learned.thresholds==expected.thresholds
    assert learned.baseline_size==expected.baseline_size
    mark_event(run_id,'下載開始',db)
    assert list_events(run_id,db).label.tolist()==['下載開始']
    finish_job(run_id,path=db)

def test_background_worker_without_browser(tmp_path):
    db=tmp_path/'background.sqlite3'
    run_id,process=launch_worker('127.0.0.1','全部介面',2,db)
    try:
        deadline=time.monotonic()+20
        rows=fetch_samples(run_id,db)
        while len(rows)<5 and time.monotonic()<deadline and process.poll() is None:
            time.sleep(.2)
            rows=fetch_samples(run_id,db)
        assert len(rows)>=5, (get_job(run_id,db),process.poll())
        assert rows.probe_status.eq('reply').all()
        gaps=pd.to_datetime(rows.timestamp).diff().dt.total_seconds().dropna()
        assert gaps.between(1,3).all(),gaps.tolist()
        assert get_job(run_id,db)['state']=='running'
    finally:
        request_stop(run_id,db)
        process.wait(timeout=12)
    assert get_job(run_id,db)['state']=='stopped'
