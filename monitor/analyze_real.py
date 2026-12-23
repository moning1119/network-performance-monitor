"""Reproduce prior real-monitoring summaries without exporting private raw traffic."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from .storage import DB_PATH, fetch_samples
from .jobs import list_events

def summarise(frame,label,start,end,expected_interval=3):
    t=pd.to_datetime(frame.timestamp)
    q=frame[(t>=start)&(t<end)]
    scored=q[q.threshold_flag.notna() & q.if_flag.notna()]
    # Show sampling completeness independently from algorithm coverage.
    gd=pd.to_datetime(q.timestamp).diff().dt.total_seconds().dropna()
    measured=q.probe_status.ne('ping_unavailable')
    n=len(q); k=len(scored)
    def rate(col): return float(scored[col].mean()) if k else None
    return dict(phase=label,start=start.isoformat(),end=end.isoformat(),samples=n,classified=k,
          expected_samples_approx=(end-start).total_seconds()/expected_interval,
          max_gap_sec=gd.max() if len(gd) else None,
          mean_rtt_ms=q.rtt_ms.mean(),median_rtt_ms=q.rtt_ms.median(),max_rtt_ms=q.rtt_ms.max(),
          mean_rx_mbps=q.rx_kbps.mean()/1000,median_rx_mbps=q.rx_kbps.median()/1000,max_rx_mbps=q.rx_kbps.max()/1000,
          mean_tx_mbps=q.tx_kbps.mean()/1000,
          no_reply_count=int((measured & q.rtt_ms.isna()).sum()),probe_count=int(measured.sum()),
          threshold_alerts=int(scored.threshold_flag.sum()),if_alerts=int(scored.if_flag.sum()),
          both_alerts=int((scored.threshold_flag.eq(1)&scored.if_flag.eq(1)).sum()),
          threshold_rate=rate('threshold_flag'),if_rate=rate('if_flag'))

def run_analysis(legacy_run,current_run,path=DB_PATH):
    old=fetch_samples(legacy_run,path)
    new=fetch_samples(current_run,path)
    events=list_events(current_run,path)
    a=pd.Timestamp(events.loc[events.label.eq('檔案下載開始'),'timestamp'].iloc[0])
    b=pd.Timestamp(events.loc[events.label.eq('實驗結束／恢復正常'),'timestamp'].iloc[0])
    old_times=[('4K 影片','00:04','00:07'),('低畫質影片','00:17','00:20'),('下載（採樣不足）','00:21','00:24')]
    legacy=[]
    for label,start,end in old_times:
        parse=lambda h: pd.Timestamp('2026-12-24T'+h+':00+08:00')
        legacy.append(summarise(old,label,parse(start),parse(end)))
    # A three-minute pre-window includes pre-activation samples; metrics and alarm coverage
    # use only classified data for the before/after comparison. Report raw count separately.
    z=new[new.threshold_flag.notna() & new.if_flag.notna()]
    first=pd.Timestamp(z.timestamp.iloc[0])
    pre_start=max(a-pd.Timedelta(minutes=3),first)
    real=[summarise(z,'下載前（模型啟用後）',pre_start,a),
          summarise(z,'檔案下載',a,b),
          summarise(z,'恢復正常',b,b+pd.Timedelta(minutes=3))]
    gaps=pd.to_datetime(new.timestamp).diff().dt.total_seconds().dropna()
    olddl=legacy[-1]; newdl=real[1]
    cadence=pd.DataFrame([dict(version='V1.0 下載區段',samples=olddl['samples'],
            duration_sec=180,expected_samples_approx=60,max_gap_sec=olddl['max_gap_sec']),
        dict(version='V1.1 下載區段',samples=newdl['samples'],duration_sec=(b-a).total_seconds(),
             expected_samples_approx=(b-a).total_seconds()/3,max_gap_sec=newdl['max_gap_sec']),
        dict(version='V1.1 完整量測',samples=len(new),duration_sec=(pd.Timestamp(new.timestamp.iloc[-1])-pd.Timestamp(new.timestamp.iloc[0])).total_seconds(),
             expected_samples_approx=(pd.Timestamp(new.timestamp.iloc[-1])-pd.Timestamp(new.timestamp.iloc[0])).total_seconds()/3+1,max_gap_sec=gaps.max(),median_gap_sec=gaps.median(),over_4_5_sec=int((gaps>4.5).sum()))])
    return pd.DataFrame(legacy),pd.DataFrame(real),cadence

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--legacy-run',default='60614290723a')
    p.add_argument('--current-run',default='58cef7cb7f4b')
    p.add_argument('--db',type=Path,default=DB_PATH)
    p.add_argument('--output',type=Path,default=Path('outputs'))
    args=p.parse_args()
    data=run_analysis(args.legacy_run,args.current_run,args.db)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,frame in zip(('real_legacy_summary.csv','real_download_summary.csv','sampling_quality_summary.csv'),data):
        frame.to_csv(args.output/name,index=False,encoding='utf-8-sig')
        print(frame.to_string(index=False))

if __name__=='__main__':
    main()

