"""Collect real ICMP/host-interface measurements without running the dashboard."""
import argparse
import time
from uuid import uuid4
from .collector import ProbeSampler
from .storage import start_run,stop_run,save_sample

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--target',default='127.0.0.1')
    p.add_argument('--interface',default='全部介面')
    p.add_argument('--interval',type=int,default=3,choices=range(2,31))
    p.add_argument('--samples',type=int,default=100)
    args=p.parse_args()
    if not 1<=args.samples<=10000: p.error('--samples must be 1-10000')
    sampler=ProbeSampler(args.target,args.interface)
    run_id=uuid4().hex[:12]
    start_run(run_id,sampler.target,sampler.interface,args.interval)
    print('run_id:',run_id)
    try:
        for n in range(args.samples):
            t=time.monotonic()
            row=sampler.sample()
            save_sample(run_id,row)
            print(n+1,row['timestamp'],row['probe_status'],row['rtt_ms'],row['loss_pct'],row['rx_kbps'],row['tx_kbps'],flush=True)
            if n+1<args.samples:
                time.sleep(max(0,args.interval-(time.monotonic()-t)))
    except KeyboardInterrupt:
        print('Stopped by user.')
    finally:
        stop_run(run_id)
if __name__=='__main__':
    main()
