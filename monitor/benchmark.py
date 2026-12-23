"""Deterministic synthetic benchmark. It is not a measurement of a real network."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
from .detectors import Detector

SCENARIOS = {
    'latency_spike': '延遲尖峰',
    'sustained_latency': '持續高延遲',
    'loss_burst': '探測未回應事件',
    'traffic_surge': '流量突增',
    'mixed': '混合事件',
}
MODELS={'threshold_flag':'統計閾值','if_flag':'Isolation Forest'}

def make_synthetic(seed=42, train_n=320, test_n=440):
    if train_n<100 or test_n<220:
        raise ValueError('Benchmark requires at least 100 baseline and 220 test points')
    rng=np.random.default_rng(seed)
    n=train_n+test_n
    t=np.arange(n)
    rtt=np.maximum(2,22+2.0*np.sin(t/37)+rng.normal(0,2.5,n))
    rx=np.maximum(0,rng.lognormal(np.log(100),.28,n))
    tx=np.maximum(0,rng.lognormal(np.log(40),.30,n))
    dropped=rng.random(n)<0.012
    labels=np.zeros(n,dtype=int)
    scenario=np.full(n,'normal',dtype=object)
    # Test-only non-overlapping episodes. Benign variation remains in the negative class.
    blocks=[(.12,.16,'latency_spike'),(.25,.32,'sustained_latency'),(.43,.49,'loss_burst'),
            (.60,.66,'traffic_surge'),(.78,.85,'mixed')]
    rx[train_n+int(.91*test_n):train_n+int(.96*test_n)]*=1.7 # benign moderate use
    for left,right,kind in blocks:
        ix=np.arange(train_n+int(left*test_n),train_n+int(right*test_n))
        labels[ix]=1
        scenario[ix]=kind
        if kind=='latency_spike': rtt[ix]+=rng.uniform(65,130,len(ix))
        if kind=='sustained_latency': rtt[ix]+=rng.uniform(23,45,len(ix))
        if kind=='loss_burst': dropped[ix]|=rng.random(len(ix))<.55
        if kind=='traffic_surge':
            rx[ix]*=rng.uniform(4,7,len(ix)); tx[ix]*=rng.uniform(3,5,len(ix))
        if kind=='mixed':
            rtt[ix]+=rng.uniform(25,60,len(ix)); dropped[ix]|=rng.random(len(ix))<.35; rx[ix]*=3
    rtt[dropped]=np.nan
    loss=pd.Series(dropped.astype(float)).rolling(20,min_periods=1).mean()*100
    return pd.DataFrame({
       'sample':t, 'timestamp':pd.date_range('2026-01-01',periods=n,freq='3s',tz='UTC').astype(str),
       'rtt_ms':rtt,'loss_pct':loss,'loss_count':np.minimum(t+1,20),'rx_kbps':rx,'tx_kbps':tx,
       'probe_status':np.where(dropped,'no_reply','reply'),
       'actual_label':labels,'scenario':scenario,
       'split':np.where(t<train_n,'baseline','test')
    })

def evaluate(y,pred):
    y=np.asarray(y,dtype=int)
    pred=np.asarray(pred,dtype=int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {
        'accuracy':accuracy_score(y,pred),
        'precision':precision_score(y,pred,zero_division=0),
        'recall':recall_score(y,pred,zero_division=0),
        'f1':f1_score(y,pred,zero_division=0),
        'false_positive_rate':float(fp/(fp+tn)) if fp+tn else 0.,
        'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
    }

def run_benchmark(seed=42):
    data=make_synthetic(seed)
    baseline=data[data.split=='baseline'].copy()
    test=data[data.split=='test'].copy()
    detector=Detector(seed).fit(baseline)
    test=pd.concat([test,detector.predict(test)],axis=1)
    rows=[]; by_scenario=[]
    for col,name in MODELS.items():
        valid=test[col].notna()
        evaluated=test.loc[valid]
        m=evaluate(evaluated.actual_label,evaluated[col])
        rows.append({'method':name,'seed':seed,'n':len(evaluated),**m})
        for scenario, label in SCENARIOS.items():
            frame=evaluated[evaluated.scenario==scenario]
            by_scenario.append({'method':name,'seed':seed,'scenario':label,'n':len(frame),'recall':float(frame[col].astype(float).mean())})
    return baseline,test,pd.DataFrame(rows),pd.DataFrame(by_scenario),detector.thresholds

def multi_seed(seeds=range(42,47)):
    results=[run_benchmark(s) for s in seeds]
    runs=pd.concat([r[2] for r in results],ignore_index=True)
    scenarios=pd.concat([r[3] for r in results],ignore_index=True)
    return runs,scenarios

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=Path('outputs'))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    base,test,metrics,scenarios,thresholds=run_benchmark(args.seed)
    pd.concat([base,test],ignore_index=True).to_csv(args.output/'synthetic_samples.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(args.output/'benchmark_metrics.csv',index=False,encoding='utf-8-sig')
    scenarios.to_csv(args.output/'scenario_recall.csv',index=False,encoding='utf-8-sig')
    runs,_=multi_seed(range(args.seed,args.seed+5))
    runs.to_csv(args.output/'multi_seed_metrics.csv',index=False,encoding='utf-8-sig')
    print(metrics.to_string(index=False))
    print('\nFive-seed means:')
    print(runs.groupby('method')[['accuracy','precision','recall','f1','false_positive_rate']].mean().to_string())
if __name__=='__main__':
    main()
