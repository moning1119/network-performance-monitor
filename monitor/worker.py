"""Independent timed sampling and inference process. Stop requests use SQLite."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import traceback
import pandas as pd
from .collector import ProbeSampler
from .detectors import Detector
from .storage import DB_PATH,connect,save_sample
from .jobs import (initialise_jobs,get_job,claim_job,pulse,finish_job,
                   save_training,request_stop_all)

def fit_frozen_baseline(run_id,cutoff,path=DB_PATH):
    with connect(path) as conn:
        data=pd.read_sql_query("""SELECT * FROM
            (SELECT * FROM samples WHERE run_id=? AND id<=? ORDER BY id DESC LIMIT 300)
            ORDER BY id""",conn,params=(run_id,cutoff))
    return Detector().fit(data)

def run_worker(run_id,path=DB_PATH,sampler_factory=ProbeSampler):
    initialise_jobs(path)
    job=get_job(run_id,path)
    if job is None: raise ValueError('Unknown collector run')
    if not claim_job(run_id,path):
        job=get_job(run_id,path)
        if job['stop_requested'] and job['state']=='stopping':
            finish_job(run_id,path=path)
        return
    try:
        sampler=sampler_factory(job['target'],job['interface'])
        detector=None
        interval=job['interval_sec']
        deadline=time.monotonic()
        next_heartbeat=deadline
        while True:
            state=get_job(run_id,path)
            if state['stop_requested'] or state['state']!='running':
                break
            # Training runs in this process, using a specific historical cutoff only.
            if detector is None and state['train_state']=='pending':
                try:
                    detector=fit_frozen_baseline(run_id,state['train_cutoff'],path)
                    save_training(run_id,detector=detector,path=path)
                except ValueError as e:
                    save_training(run_id,error=e,path=path)
            now=time.monotonic()
            if now>=next_heartbeat:
                pulse(run_id,path)
                next_heartbeat=now+2
            if now>=deadline:
                row=sampler.sample()
                # Do not pull a new sample for a stopped job after a timeout.
                state=get_job(run_id,path)
                if state['stop_requested'] or state['state']!='running': break
                if detector is not None:
                    row.update(detector.predict(pd.DataFrame([row])).iloc[0].to_dict())
                save_sample(run_id,row,path)
                pulse(run_id,path)
                # Preserve the cadence rather than accumulate rendering/probe overhead.
                # If a probe took too long, skip missed slots; do not issue bursts to catch up.
                deadline+=interval
                end=time.monotonic()
                if deadline<end:
                    deadline+=((end-deadline)//interval+1)*interval
            # Check stop/training requests even during the wait.
            time.sleep(max(0.01,min(.2,deadline-time.monotonic())))
        finish_job(run_id,path=path)
    except KeyboardInterrupt:
        finish_job(run_id,path=path)
    except Exception as e:
        finish_job(run_id,'error',str(e),path)
        traceback.print_exc()
        raise

def main():
    parser=argparse.ArgumentParser(description='Independent network monitor background worker')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run-id')
    group.add_argument('--stop-all',action='store_true',help='Request cooperative shutdown of all background monitors')
    parser.add_argument('--db',type=Path,default=DB_PATH)
    args=parser.parse_args()
    if args.stop_all:
        print(f'Stop requested for {request_stop_all(args.db)} background run(s).')
    else:
        run_worker(args.run_id,args.db)

if __name__=='__main__':
    main()
