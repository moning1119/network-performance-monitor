from __future__ import annotations
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from monitor.collector import interface_names, validate_target
from monitor.detectors import valid_mask
from monitor.storage import fetch_samples, list_runs
from monitor.jobs import (initialise_jobs, get_job, launch_worker, latest_active_job, request_stop,
                          request_baseline, heartbeat_old, clear_stale_job, ACTIVE_STATES, mark_event, list_events)
from monitor.benchmark import run_benchmark, multi_seed, SCENARIOS

st.set_page_config(page_title="Network Performance Monitor",page_icon="📡",layout="wide")
st.markdown("""
<style>
.block-container{padding-top:2rem; padding-bottom:2rem; max-width:1440px}
[data-testid="stMetric"]{background:white;border:1px solid #DCE6EF;border-radius:12px;padding:14px 16px;box-shadow:0 2px 8px #1c3e5a08}
[data-testid="stSidebar"]{border-right:1px solid #D9E3ED}
h1{letter-spacing:-.035em}
h2{letter-spacing:-.02em}
</style>
""",unsafe_allow_html=True)
initialise_jobs()
if 'run_id' not in st.session_state:
    active=latest_active_job()
    st.session_state.run_id=active['run_id'] if active else None
job=get_job(st.session_state.run_id) if st.session_state.run_id else None
if not job or job['state'] not in ACTIVE_STATES:
    active=latest_active_job()
    if active:
        job=active
        st.session_state.run_id=job['run_id']
running=bool(job and job['state'] in ACTIVE_STATES)

BLUE='#147D92'; PURPLE='#7954B3'; ORANGE='#D87831'; GREY='#61768A'; RED='#B52940'; GREEN='#238963'

def format_value(v,unit='',dec=1):
    if v is None or pd.isna(v): return '—'
    return f'{float(v):,.{dec}f}{unit}'

def prepare(frame):
    d=frame.copy()
    d['x']=d['sample'] if 'sample' in d.columns else pd.to_datetime(d['timestamp'],errors='coerce')
    return d

def plot_metrics(frame, synthetic=False):
    d=prepare(frame)
    fig=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.067,row_heights=[.29,.26,.31,.14],subplot_titles=('RTT 往返延遲 (ms)','最近 20 次 ICMP 未回應率 (%)','介面傳輸速率 (kbps)','異常警示（綜合四項特徵）'))
    traces=[('rtt_ms','RTT',BLUE,1),('loss_pct','未回應率',ORANGE,2),('rx_kbps','接收 RX',BLUE,3),('tx_kbps','傳送 TX',PURPLE,3)]
    for col,name,color,row in traces:
        fig.add_trace(go.Scatter(x=d.x,y=d[col],name=name,mode='lines+markers' if len(d)<40 else 'lines',
                      line={'color':color,'width':2},marker={'size':4},customdata=d.timestamp,
                      hovertemplate='%{customdata}<br>'+name+'：%{y:.2f}<extra></extra>',connectgaps=False),row=row,col=1)
    for col,name,color,symbol,level in [
        ('threshold_flag','統計閾值警示',ORANGE,'diamond',1),
        ('if_flag','IF 警示',PURPLE,'x',2)]:
        if col not in d: continue
        flagged=d[pd.to_numeric(d[col],errors='coerce').fillna(0).astype(int).eq(1)]
        if len(flagged):
            fig.add_trace(go.Scatter(x=flagged.x,y=[level]*len(flagged),mode='markers',name=name,
                                     marker={'color':color,'symbol':symbol,'size':8},
                                     customdata=flagged.timestamp,
                                     hovertemplate='%{customdata}<br>'+name+'<extra></extra>'),row=4,col=1)
    if synthetic:
        for key,title in SCENARIOS.items():
            block=d[d.scenario==key]
            if not block.empty:
                fig.add_vrect(x0=block.x.min()-.5,x1=block.x.max()+.5,fillcolor=RED,opacity=.10,
                              line_width=0,row='all',col=1,annotation_text=title,
                              annotation_position='top left',annotation_font_size=10)
    fig.update_layout(height=760,margin=dict(l=12,r=12,t=46,b=36),paper_bgcolor='white',plot_bgcolor='#F8FAFC',
                      legend=dict(orientation='h',y=1.07,x=1,xanchor='right'),hovermode='x unified',
                      font={'color':'#19374F','size':12})
    fig.update_yaxes(gridcolor='#E3EBF2',rangemode='tozero')
    fig.update_yaxes(range=[0,100],row=2,col=1)
    fig.update_yaxes(range=[.45,2.55],tickmode='array',tickvals=[1,2],ticktext=['閾值','IF'],row=4,col=1)
    fig.update_xaxes(title_text='樣本序號' if synthetic else '量測時間',row=4,col=1,gridcolor='#E3EBF2')
    return fig

def csv_download(frame,label,key,name):
    st.download_button(label,frame.to_csv(index=False).encode('utf-8-sig'),file_name=name,mime='text/csv',key=key)

def alert_table(df):
    if df.empty: return
    base=df.copy()
    for col in ('threshold_flag','if_flag'):
        if col not in base: base[col]=0
    flagged=base[pd.to_numeric(base.threshold_flag,errors='coerce').fillna(0).astype(int).eq(1) | pd.to_numeric(base.if_flag,errors='coerce').fillna(0).astype(int).eq(1)]
    if flagged.empty:
        st.caption('目前紀錄中沒有已標記的異常。未啟用偵測不代表網路正常。')
        return
    cols=['timestamp','rtt_ms','loss_pct','rx_kbps','tx_kbps','threshold_flag','threshold_reason','if_flag','if_score']
    st.dataframe(flagged[[c for c in cols if c in flagged]].tail(30).iloc[::-1],hide_index=True,use_container_width=True)

with st.sidebar:
    st.markdown('### Network Monitor')
    st.caption('網路監控及異常分析')
    nav=st.radio('功能', ['即時監控','人工模擬與模型比較','歷史紀錄'],label_visibility='collapsed')
    st.divider()
    st.caption('資料來源')
    st.markdown('ICMP 探測 · 系統介面計數器')
    if running:
        st.success('背景監控執行中，即使切換分頁也會持續採樣。')
        if nav!='即時監控' and st.button('結束目前監控',use_container_width=True):
            request_stop(job['run_id'])
            st.rerun()

if nav=='即時監控':
    st.title('網路效能即時監控')
    st.caption('背景程序獨立採樣及偵測，網頁只讀取資料庫與送出控制指令。')
    a,b,c=st.columns([2,2,1])
    target=a.text_input('探測目標',value=job['target'] if job else '127.0.0.1',disabled=running,
                        help='本機測試預設為 127.0.0.1；可改為經授權的路由器或單一主機。')
    interfaces=interface_names()
    iface=b.selectbox('網路介面',interfaces,index=interfaces.index(job['interface']) if job and job['interface'] in interfaces else 0,disabled=running)
    intervals=[2,3,5,10,15,30]
    interval=c.selectbox('採樣頻率（秒）',intervals,index=intervals.index(job['interval_sec']) if job and job['interval_sec'] in intervals else 1,disabled=running)
    p,q,spacer=st.columns([1,1,4])
    if p.button('▶ 開始監控',type='primary',disabled=running,use_container_width=True):
        try:
            target=validate_target(target)
            run_id,_=launch_worker(target,iface,interval)
            st.session_state.run_id=run_id
            st.session_state.pop('confirm_normal',None)
            st.rerun()
        except (ValueError,RuntimeError,OSError) as e: st.error(str(e))
    if q.button('■ 停止監控',disabled=(not running or job['state']=='stopping') if job else True,use_container_width=True):
        request_stop(job['run_id'])
        st.rerun()
    st.caption('結束實驗請按「停止監控」；僅關閉瀏覽器並不會停止背景程序。')

    if not st.session_state.run_id:
        st.info('選擇目標後按「開始監控」。先以至少 20 次探測建立未回應率視窗。')
        st.caption('127.0.0.1 是本機迴路測試，不代表 Internet 連線效能。')
    else:
        @st.fragment(run_every=job['interval_sec'] if running else None)
        def live_panel():
            current=get_job(st.session_state.run_id)
            if not current:
                st.error('找不到背景監控紀錄。')
                return
            active=current['state'] in ACTIVE_STATES
            if running and not active:
                st.rerun()
            status_names={'starting':'啟動中','running':'背景監控中','stopping':'停止中','stopped':'已停止','error':'異常停止'}
            st.markdown(f"**{status_names[current['state']]}** · 目標 `{current['target']}` · 介面 {current['interface']}")
            if heartbeat_old(current):
                st.error('背景程序長時間未更新心跳，請確認執行狀況。')
                if st.button('清除逾時監控紀錄',key='clear_stale'):
                    try:
                        clear_stale_job(current['run_id'])
                        st.rerun()
                    except RuntimeError as e: st.error(str(e))
            elif current['state']=='error':
                st.error(current['error_message'] or '背景監控異常停止。')
            data=fetch_samples(current['run_id'],limit=600)
            if data.empty:
                st.info('等待背景程序的第一筆資料...')
                return
            last=data.iloc[-1]
            st.caption(f"最近採樣：{last.timestamp} · 背景程序心跳：{current['heartbeat']}")
            a,b,c,d=st.columns(4)
            a.metric('RTT',format_value(last.rtt_ms,' ms'))
            b.metric(f'未回應率（{last.loss_count}/20 筆）',format_value(last.loss_pct,' %'))
            c.metric('接收速率',format_value(last.rx_kbps,' kbps'))
            d.metric('傳送速率',format_value(last.tx_kbps,' kbps'))
            intervals=pd.to_datetime(data.timestamp).diff().dt.total_seconds().dropna()
            if len(intervals):
                expected=current['interval_sec']
                med=intervals.median(); max_gap=intervals.max(); gaps=int((intervals>1.5*expected).sum())
                st.caption(f'採樣品質（最近 {len(data)} 筆）：目標 {expected} 秒｜間隔中位數 {med:.1f} 秒｜最大間隔 {max_gap:.1f} 秒｜超過 {1.5*expected:g} 秒間隔 {gaps} 次')
            if last.probe_status=='ping_unavailable':
                st.error('無法執行 ping 指令；本次未納入未回應率計算。')
            elif last.probe_status!='reply':
                st.warning('目前 ICMP 未回應；可能因阻擋、逾時、名稱解析或連線問題，不能直接視為實際資料封包遺失。')
            st.plotly_chart(plot_metrics(data),use_container_width=True,key='live_chart')
            st.caption('接收與傳送速率是所選本機介面的合計傳輸量，並非探測目標的專屬吞吐量。RTT 小於 1 ms 以 0.5 ms 估計顯示。')
            st.subheader('基準學習與異常事件')
            usable=int(valid_mask(data.tail(300)).sum())
            train_state=current['train_state']
            if train_state=='ready':
                st.success(f"偵測啟用：{current['baseline_size']} 筆凍結基準。模型不會使用新資料重新訓練。")
                limits=json.loads(current['thresholds_json'])
                st.dataframe(pd.DataFrame({'特徵':['RTT (ms)','未回應率 (%)','RX (kbps)','TX (kbps)'],
                    '統計閾值':[limits[k] for k in ('rtt_ms','loss_pct','rx_kbps','tx_kbps')]}),hide_index=True,use_container_width=True)
            elif train_state=='pending':
                st.info('背景程序正在訓練凍結基準，稍候將自動啟用偵測。')
            else:
                if train_state=='error': st.error(current['train_message'])
                st.write(f'目前有 {usable} 筆有效基準候選；至少需要 50 筆有效資料（20 次探測暖身後）。')
                normal=st.checkbox('我確認本次監控的最近有效資料屬於正常基準',key='confirm_normal')
                if st.button('建立基準、啟用雙模型偵測',disabled=not(normal and usable>=50 and current['state']=='running'),key='train_live'):
                    try:
                        request_baseline(current['run_id'])
                        st.info('已送出基準訓練請求。')
                    except (ValueError,RuntimeError) as e: st.error(str(e))
            alert_table(data)
            st.subheader('實驗時間標記')
            st.caption('操作前後各記一次，為外部活動留下時間戳；標記不是安全事件或故障真值。')
            mark_a,mark_b=st.columns([3,1])
            label=mark_a.selectbox('目前情境',['正常使用開始','4K 影片開始','低畫質影片開始','檔案下載開始','實驗結束／恢復正常'],key='experiment_label',label_visibility='collapsed')
            if mark_b.button('記錄時間',disabled=current['state']!='running',use_container_width=True,key='mark_event'):
                try:
                    marked=mark_event(current['run_id'],label)
                    st.success('已記錄：'+marked)
                except (ValueError,RuntimeError) as e: st.error(str(e))
            events=list_events(current['run_id'])
            if not events.empty:
                st.dataframe(events.tail(20).iloc[::-1],hide_index=True,use_container_width=True)
                csv_download(events,'下載實驗時間標記','live_events',f"events_{current['run_id']}.csv")
            full=fetch_samples(current['run_id'])
            csv_download(full,'下載本次監控 CSV','live_export',f"monitor_{current['run_id']}.csv")
            st.caption(f'共 {len(full)} 筆紀錄；圖表顯示最近最多 600 筆。')
        live_panel()

elif nav=='人工模擬與模型比較':
    st.title('異常偵測方法比較')
    st.warning('本頁使用人工合成資料，比較模型在已知模擬事件中的表現。不是實地網路量測結果。')
    with st.expander('實驗設計與標記規則',expanded=False):
        st.markdown('''
- 320 筆基準資料與 440 筆測試資料，按時間順序分離；前 19 筆基準作為滾動視窗暖身。
- 測試資料包含延遲尖峰、持續高延遲、未回應、流量突增與混合事件。人工事件區間標記為異常，正常變動及適度流量提升標記為正常。
- 統計閾值依基準中位數及 MAD 加上固定最小裕度；Isolation Forest 以正常基準擬合，不使用測試標籤調整閾值。
- 未回應時 RTT 缺值，以基準中位數填補供模型計算，但保留探測未回應率；資料視窗延續會造成事件結束後的延遲告警。
- Precision、Recall、F1、誤報率均按樣本計算，不等於事件偵測率或實際環境表現。
''')
    seed=int(st.number_input('可重現的亂數種子',min_value=0,max_value=999999,value=42,step=1))
    @st.cache_data
    def cached_benchmark(seed):
        return run_benchmark(seed)
    baseline,test,metrics,scenarios,thresholds=cached_benchmark(seed)
    a,b=st.columns(2)
    for col,(_,row) in zip((a,b),metrics.iterrows()):
        col.metric(row.method+' · F1',f'{row.f1:.3f}')
        col.caption(f"Precision {row.precision:.3f} · Recall {row.recall:.3f} · 誤報率 {row.false_positive_rate:.1%}")
    st.plotly_chart(plot_metrics(test,synthetic=True),use_container_width=True)
    st.caption('淡紅背景為人工注入事件；菱形與叉號則為模型的警示點，不代表地面真值。')
    st.subheader('比較結果')
    display=metrics.copy()
    for col in ['accuracy','precision','recall','f1','false_positive_rate']:
        display[col]=display[col].round(4)
    st.dataframe(display,hide_index=True,use_container_width=True)
    chart=go.Figure()
    for name,g in scenarios.groupby('method',sort=False):
        chart.add_bar(name=name,x=g.scenario,y=g.recall,marker_color=BLUE if name=='統計閾值' else PURPLE)
    chart.update_layout(height=350,barmode='group',yaxis={'range':[0,1.05],'tickformat':'.0%'},paper_bgcolor='white',plot_bgcolor='#F8FAFC',
                        margin=dict(l=10,r=10,t=20,b=30),legend={'orientation':'h','y':1.12})
    st.markdown('**各事件樣本召回率**')
    st.plotly_chart(chart,use_container_width=True)
    st.subheader('穩健性：五組亂數種子')
    @st.cache_data
    def cached_multi(seed):
        return multi_seed(range(seed,seed+5))
    runs,scenario_runs=cached_multi(seed)
    summary=runs.groupby('method')[['accuracy','precision','recall','f1','false_positive_rate']].agg(['mean','std'])
    summary.columns=[f'{a} {b}' for a,b in summary.columns]
    st.dataframe(summary.round(4),use_container_width=True)
    col1,col2,col3=st.columns(3)
    with col1: csv_download(pd.concat([baseline,test],ignore_index=True),'下載人工合成樣本','synthetic_download','synthetic_samples.csv')
    with col2: csv_download(metrics,'下載單次指標','metrics_download','benchmark_metrics.csv')
    with col3: csv_download(runs,'下載五組實驗指標','multiseed_download','multi_seed_metrics.csv')

else:
    st.title('監控歷史')
    st.caption('SQLite 保存真實量測紀錄；人工模擬資料不會寫入此處。')
    runs=list_runs()
    if runs.empty:
        st.info('尚無監控資料，請先執行即時監控或使用命令列採樣。')
    else:
        choices={f"{r.started_at} · {r.target} · {r.interface} · {r.sample_count} 筆":r.run_id for r in runs.itertuples()}
        key=st.selectbox('選擇監控紀錄',list(choices))
        df=fetch_samples(choices[key])
        st.dataframe(runs[['started_at','target','interface','interval_sec','sample_count']],hide_index=True,use_container_width=True)
        if not df.empty:
            col1,col2,col3=st.columns(3)
            col1.metric('樣本數',len(df))
            col2.metric('RTT 中位數',format_value(df.rtt_ms.median(),' ms'))
            measured=df.probe_status.ne('ping_unavailable')
            col3.metric('整次探測未回應率',format_value(100*df.loc[measured,'rtt_ms'].isna().mean() if measured.any() else None,' %'))
            st.plotly_chart(plot_metrics(df.tail(600)),use_container_width=True)
            st.subheader('異常事件')
            alert_table(df)
            st.dataframe(df.tail(100).iloc[::-1],hide_index=True,use_container_width=True)
            csv_download(df,'匯出監控資料','history_export',f'monitor_{choices[key]}.csv')
            events=list_events(choices[key])
            if not events.empty:
                st.subheader('實驗時間標記')
                st.dataframe(events,hide_index=True,use_container_width=True)
                csv_download(events,'匯出實驗時間標記','history_events',f'events_{choices[key]}.csv')

