"""SQLite history. Raw observation, model output and run provenance are separate."""
from __future__ import annotations
import sqlite3
import os
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime
import pandas as pd

DB_PATH = Path(os.environ.get('MONITOR_DB_PATH', Path(__file__).resolve().parents[1] / 'data' / 'monitor.sqlite3')).resolve()
SAMPLE_FIELDS = [
    'timestamp','target','interface','rtt_ms','probe_status','loss_pct','loss_count',
    'rx_kbps','tx_kbps','threshold_flag','threshold_reason','if_flag','if_score',
]

@contextmanager
def connect(path=DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    try:
        conn.execute('PRAGMA foreign_keys=ON')
        with conn:
            yield conn
    finally:
        conn.close()

def initialise(path=DB_PATH):
    with connect(path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, target TEXT NOT NULL,
            interface TEXT NOT NULL, interval_sec INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'running'
        );
        CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id),
            timestamp TEXT, target TEXT, interface TEXT, rtt_ms REAL, probe_status TEXT,
            loss_pct REAL, loss_count INTEGER, rx_kbps REAL, tx_kbps REAL,
            threshold_flag INTEGER, threshold_reason TEXT, if_flag INTEGER, if_score REAL
        );
        CREATE INDEX IF NOT EXISTS samples_run ON samples(run_id,id);
        """)

def _clean(value):
    if value is None or pd.isna(value):
        return None
    if hasattr(value, 'item'):
        return value.item()
    return value

def start_run(run_id,target,interface,interval_sec,path=DB_PATH):
    initialise(path)
    with connect(path) as conn:
        conn.execute('INSERT INTO runs(run_id,started_at,target,interface,interval_sec) VALUES(?,?,?,?,?)',
                     (run_id,datetime.now().astimezone().isoformat(timespec='seconds'),target,interface,interval_sec))

def stop_run(run_id,path=DB_PATH):
    with connect(path) as conn:
        conn.execute("UPDATE runs SET status='stopped' WHERE run_id=?", (run_id,))

def save_sample(run_id, row, path=DB_PATH):
    fields=['run_id']+SAMPLE_FIELDS
    with connect(path) as conn:
        conn.execute('INSERT INTO samples ('+','.join(fields)+') VALUES ('+','.join('?' for _ in fields)+')',
                     [run_id]+[_clean(row.get(k)) for k in SAMPLE_FIELDS])

def fetch_samples(run_id, path=DB_PATH, limit=None):
    initialise(path)
    with connect(path) as conn:
        if limit is None:
            return pd.read_sql_query('SELECT * FROM samples WHERE run_id=? ORDER BY id',conn,params=(run_id,))
        return pd.read_sql_query('SELECT * FROM (SELECT * FROM samples WHERE run_id=? ORDER BY id DESC LIMIT ?) ORDER BY id',conn,params=(run_id,int(limit)))

def list_runs(path=DB_PATH):
    initialise(path)
    with connect(path) as conn:
        return pd.read_sql_query('''SELECT r.*, COUNT(s.id) AS sample_count FROM runs r
            LEFT JOIN samples s ON s.run_id=r.run_id GROUP BY r.run_id ORDER BY started_at DESC''',conn)

