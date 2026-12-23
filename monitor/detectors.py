"""Two causal, baseline-trained anomaly detectors."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

FEATURES = ['rtt_ms','loss_pct','rx_kbps','tx_kbps']
MIN_BASELINE = 50

def feature_frame(data) -> pd.DataFrame:
    frame = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data.copy()
    for col in FEATURES:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors='coerce').replace([np.inf,-np.inf],np.nan)
    return frame[FEATURES]

def valid_mask(data: pd.DataFrame) -> pd.Series:
    x = feature_frame(data)
    available = x['loss_pct'].notna() & x['rx_kbps'].notna() & x['tx_kbps'].notna()
    if 'loss_count' in data:
        available &= pd.to_numeric(data['loss_count'],errors='coerce').ge(20)
    if 'probe_status' in data:
        available &= data['probe_status'].ne('ping_unavailable')
    # A missing RTT after an ICMP no-reply is meaningful via the loss feature.
    return available

class Detector:
    """Fit only on user-confirmed normal baseline; never fit on evaluation rows."""
    def __init__(self, seed=42):
        self.seed=seed
        self.model=None
        self.thresholds={}
        self.baseline_size=0

    def fit(self, baseline):
        baseline = pd.DataFrame(baseline)
        x = feature_frame(baseline)[valid_mask(baseline)]
        if len(x)<MIN_BASELINE or x['rtt_ms'].notna().sum() < MIN_BASELINE//2:
            raise ValueError(f'至少需要 {MIN_BASELINE} 筆有效且正常的基準資料（至少半數有 RTT），並完成 20 筆暖身。')
        self.imputer = SimpleImputer(strategy='median')
        arr = self.imputer.fit_transform(x)
        self.baseline_size=len(x)
        # Heuristic margins are fixed before looking at the test labels.
        for j,col in enumerate(FEATURES):
            med=float(np.median(arr[:,j]))
            robust_sigma=float(1.4826*np.median(np.abs(arr[:,j]-med)))
            margin={'rtt_ms':15.0,'loss_pct':15.0,'rx_kbps':max(50.,med*2.),'tx_kbps':max(50.,med*2.)}[col]
            self.thresholds[col]=med+max(4*robust_sigma,margin)
        self.thresholds['loss_pct']=min(100.,self.thresholds['loss_pct'])
        self.model = IsolationForest(n_estimators=150,contamination=.03,random_state=self.seed,n_jobs=1)
        self.model.fit(arr)
        return self

    def predict(self, data):
        if self.model is None:
            raise RuntimeError('Detector has not been trained')
        frame=pd.DataFrame(data)
        x=feature_frame(frame)
        valid=valid_mask(frame)
        out=pd.DataFrame(index=frame.index,columns=['threshold_flag','threshold_reason','if_flag','if_score'])
        if not valid.any():
            return out
        actual=x.loc[valid]
        exceeds=actual.gt(pd.Series(self.thresholds))
        flags=exceeds.any(axis=1)
        labels={'rtt_ms':'延遲','loss_pct':'未回應率','rx_kbps':'接收流量','tx_kbps':'傳送流量'}
        out.loc[valid,'threshold_flag']=flags.astype(int)
        out.loc[valid,'threshold_reason']=exceeds.apply(lambda row: '、'.join(labels[k] for k in FEATURES if row[k]),axis=1)
        arr=self.imputer.transform(actual)
        scores=-self.model.decision_function(arr)
        out.loc[valid,'if_score']=scores
        out.loc[valid,'if_flag']=(scores>0).astype(int)
        return out
