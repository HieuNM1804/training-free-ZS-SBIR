"""Seen-only model choice after the first complete text baseline."""
from pathlib import Path
import json, os, psutil, subprocess, sys, time, traceback
P=Path('/kaggle/working/clip-rank');S=P/'public-text-query';O=P/'anchor-seen-v1'
O.mkdir(exist_ok=True)

def status(phase,**extra):
    value=dict(phase=phase,pid=os.getpid(),timestamp=time.time(),**extra)
    tmp=O/'pipeline.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(O/'pipeline.json')
    print(json.dumps(value),flush=True)

def workers(script,directory):
    group=[]
    for gpu,dataset in enumerate(['sketchy','tuberlin']):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2')
        with (directory/(dataset+'.log')).open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(script),dataset],cwd=S,env=env,stdout=log,stderr=subprocess.STDOUT)
        group.append(p)
    status('running',script=script.name,workers=[p.pid for p in group])
    for p in group:
        if p.wait():raise RuntimeError(f'Worker {p.pid} failed')

def main(pid):
    status('waiting_for_baseline',baseline_pid=pid)
    while True:
        state=json.loads((P/'text-top1-full-v1/pipeline.json').read_text())
        if state['phase']=='complete':break
        if state['phase']=='failed':raise RuntimeError(state)
        if not psutil.pid_exists(pid):raise RuntimeError('Baseline process is absent')
        time.sleep(10)
    cache=P/'strict-seen-development-v2';cache.mkdir(exist_ok=True)
    workers(S/'strict_seen_cache.py',cache)
    workers(S/'anchor_seen.py',O)
    reports=[json.loads((O/(d+'.json')).read_text()) for d in ['sketchy','tuberlin']]
    choices=sorted(reports[0]['reports'])
    scores={c:sum(r['reports'][c]['macro_mAP'] for r in reports)/2 for c in choices}
    selected=max(choices,key=lambda c:(scores[c],c))
    lock=dict(selected=selected,seen_macro_mAP=scores,selection='equal mean of dataset macro mAP',
        one_configuration_for_all_unseen_splits=True,unseen_metrics_used=False,training=False)
    (O/'selection.json').write_text(json.dumps(lock,indent=2));status('complete',selection=lock)

if __name__=='__main__':
    try:main(int(sys.argv[1]))
    except Exception:status('failed',error=traceback.format_exc());raise
