"""SQLite control plane for background collectors. No Streamlit dependency."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sqlite3
import pandas as pd
import sys
from datetime import datetime
from uuid import uuid4
from .collector import validate_target, interface_names
from .storage import DB_PATH, connect, initialise

ACTIVE_STATES = ('starting','running','stopping')
PROJECT_ROOT = Path(__file__).resolve().parents[1]

def stamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')

def initialise_jobs(path=DB_PATH):
    initialise(path)
    with connect(path) as conn:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute("""
        CREATE TABLE IF NOT EXISTS collector_jobs (
            run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
            state TEXT NOT NULL,
            created_at TEXT NOT NULL,
            heartbeat TEXT NOT NULL,
            pid INTEGER,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            train_state TEXT NOT NULL DEFAULT 'idle',
            train_cutoff INTEGER,
            baseline_size INTEGER,
            thresholds_json TEXT,
            train_message TEXT,
            error_message TEXT
        )
        """)
        conn.execute("""CREATE TABLE IF NOT EXISTS experiment_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id),
            timestamp TEXT NOT NULL, label TEXT NOT NULL)""")

def get_job(run_id,path=DB_PATH):
    with connect(path) as conn:
        conn.row_factory=sqlite3.Row
        result=conn.execute("""SELECT j.*,r.target,r.interface,r.interval_sec FROM collector_jobs j
                         JOIN runs r ON j.run_id=r.run_id WHERE j.run_id=?""",(run_id,)).fetchone()
    return dict(result) if result else None

def latest_active_job(path=DB_PATH):
    with connect(path) as conn:
        row=conn.execute("SELECT run_id FROM collector_jobs WHERE state IN ('starting','running','stopping') ORDER BY created_at DESC LIMIT 1").fetchone()
    return get_job(row[0],path) if row else None

def heartbeat_old(job,now=None):
    if job['state'] not in ACTIVE_STATES: return False
    now=now or datetime.now().astimezone()
    age=(now-datetime.fromisoformat(job['heartbeat'])).total_seconds()
    # A probe may time out; leave adequate room for process initialization and model fitting.
    return age > max(25, 3*job['interval_sec']+10)

def create_job(target,interface,interval,path=DB_PATH):
    target=validate_target(target)
    if interface not in interface_names(): raise ValueError('找不到指定的網路介面。')
    if int(interval) not in (2,3,5,10,15,30): raise ValueError('不支援的採樣間隔。')
    initialise_jobs(path)
    run_id=uuid4().hex[:12]
    now=stamp()
    with connect(path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        if conn.execute("SELECT 1 FROM collector_jobs WHERE state IN ('starting','running','stopping') LIMIT 1").fetchone():
            raise RuntimeError('已有背景監控執行中；請先停止現有監控。')
        conn.execute('INSERT INTO runs(run_id,started_at,target,interface,interval_sec) VALUES(?,?,?,?,?)',
                     (run_id,now,target,interface,int(interval)))
        conn.execute('INSERT INTO collector_jobs(run_id,state,created_at,heartbeat) VALUES(?,?,?,?)',
                     (run_id,'starting',now,now))
    return run_id

def launch_worker(target,interface,interval,path=DB_PATH):
    run_id=create_job(target,interface,interval,path)
    logs=Path(path).resolve().parent/'worker_logs'
    logs.mkdir(parents=True,exist_ok=True)
    try:
        with (logs/f'{run_id}.log').open('ab') as f:
            p=subprocess.Popen([sys.executable,'-m','monitor.worker','--run-id',run_id,'--db',str(Path(path).resolve())],
                               cwd=PROJECT_ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                               start_new_session=os.name!='nt')
        with connect(path) as conn:
            conn.execute('UPDATE collector_jobs SET pid=? WHERE run_id=?',(p.pid,run_id))
        return run_id,p
    except Exception as e:
        finish_job(run_id,'error',str(e),path)
        raise

def claim_job(run_id,path=DB_PATH):
    with connect(path) as conn:
        cur=conn.execute("""UPDATE collector_jobs SET state='running',heartbeat=?,pid=?
                         WHERE run_id=? AND state='starting' AND stop_requested=0""",
                         (stamp(),os.getpid(),run_id))
        return cur.rowcount==1

def pulse(run_id,path=DB_PATH):
    with connect(path) as conn:
        conn.execute("UPDATE collector_jobs SET heartbeat=? WHERE run_id=? AND state IN ('starting','running','stopping')",(stamp(),run_id))

def request_stop(run_id,path=DB_PATH):
    with connect(path) as conn:
        conn.execute("""UPDATE collector_jobs SET stop_requested=1,state='stopping'
            WHERE run_id=? AND state IN ('starting','running')""",(run_id,))

def request_stop_all(path=DB_PATH):
    initialise_jobs(path)
    with connect(path) as conn:
        cur=conn.execute("""UPDATE collector_jobs SET stop_requested=1,state='stopping'
            WHERE state IN ('starting','running')""")
        return cur.rowcount

def finish_job(run_id,state='stopped',error=None,path=DB_PATH):
    assert state in ('stopped','error')
    with connect(path) as conn:
        cur=conn.execute("UPDATE collector_jobs SET state=?,heartbeat=?,error_message=? WHERE run_id=? AND state IN ('starting','running','stopping')",
                     (state,stamp(),error,run_id))
        if cur.rowcount:
            conn.execute("UPDATE runs SET status=? WHERE run_id=?",(state,run_id))

def request_baseline(run_id,path=DB_PATH):
    """Freeze the training cutoff at request time, excluding every later sample."""
    with connect(path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        cutoff=conn.execute('SELECT MAX(id) FROM samples WHERE run_id=?',(run_id,)).fetchone()[0]
        if cutoff is None: raise ValueError('尚無基準資料。')
        cur=conn.execute("""UPDATE collector_jobs SET train_state='pending',train_cutoff=?,train_message=NULL
            WHERE run_id=? AND state='running' AND train_state IN ('idle','error') AND stop_requested=0""",(cutoff,run_id))
        if cur.rowcount!=1: raise RuntimeError('目前無法要求訓練；模型可能已啟用或監控已停止。')
    return cutoff

def save_training(run_id,detector=None,error=None,path=DB_PATH):
    with connect(path) as conn:
        if error is not None:
            conn.execute("UPDATE collector_jobs SET train_state='error',train_message=? WHERE run_id=?",(str(error),run_id))
        else:
            conn.execute("""UPDATE collector_jobs SET train_state='ready',baseline_size=?,thresholds_json=?,train_message=NULL
                WHERE run_id=?""",(detector.baseline_size,json.dumps(detector.thresholds),run_id))


def clear_stale_job(run_id,path=DB_PATH):
    """End a stale control record without terminating an arbitrary OS process."""
    job=get_job(run_id,path)
    if job is None or not heartbeat_old(job):
        raise RuntimeError('背景程序仍有心跳，不能清除。')
    with connect(path) as conn:
        cur=conn.execute("""UPDATE collector_jobs SET stop_requested=1,state='error',error_message='背景監控心跳逾時'
            WHERE run_id=? AND heartbeat=? AND state IN ('starting','running','stopping')""",(run_id,job['heartbeat']))
        if cur.rowcount!=1: raise RuntimeError('背景程序已更新狀態，請重新確認。')
        conn.execute("UPDATE runs SET status='error' WHERE run_id=?",(run_id,))

def mark_event(run_id,label,path=DB_PATH):
    label=label.strip()
    if not label or len(label)>100: raise ValueError('實驗標記需為 1 至 100 字。')
    now=stamp()
    with connect(path) as conn:
        if not conn.execute("SELECT 1 FROM collector_jobs WHERE run_id=? AND state='running'",(run_id,)).fetchone():
            raise RuntimeError('只有背景監控執行時可建立事件標記。')
        conn.execute("INSERT INTO experiment_events(run_id,timestamp,label) VALUES(?,?,?)",(run_id,now,label))
    return now

def list_events(run_id,path=DB_PATH):
    with connect(path) as conn:
        return pd.read_sql_query('SELECT timestamp,label FROM experiment_events WHERE run_id=? ORDER BY id',conn,params=(run_id,))
