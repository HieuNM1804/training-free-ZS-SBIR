"""Evaluate only the single locked seen-selected transform on full unseen."""
from pathlib import Path
import json, os, psutil, subprocess, sys, time, traceback
P=Path('/kaggle/working/clip-rank');S=P/'public-text-query';O=P/'text-anchor-full-v1'
O.mkdir(exist_ok=True)

def status(phase,**fields):
    record=dict(phase=phase,pid=os.getpid(),timestamp=time.time(),**fields)
    tmp=O/'pipeline.tmp';tmp.write_text(json.dumps(record,indent=2));tmp.replace(O/'pipeline.json')
    print(json.dumps(record),flush=True)

def main(seen_pid):
    status('waiting_for_seen_selection',seen_pid=seen_pid)
    while True:
        value=json.loads((P/'anchor-seen-v1/pipeline.json').read_text())
        if value['phase']=='complete':break
        if value['phase']=='failed':raise RuntimeError(value)
        if not psutil.pid_exists(seen_pid):raise RuntimeError('Seen worker absent without complete result')
        time.sleep(10)
    selected=json.loads((P/'anchor-seen-v1/selection.json').read_text())
    assert selected['unseen_metrics_used'] is False
    for group in [['sketchy_1','sketchy_2'],['tuberlin']]:
        workers=[]
        for gpu,split in enumerate(group):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2')
            with (O/(split+'.log')).open('w') as log:
                worker=subprocess.Popen([sys.executable,'-u',str(S/'text_top1_run.py'),split,'anchor'],
                    cwd=S,env=env,stdout=log,stderr=subprocess.STDOUT)
            workers.append(worker)
        status('evaluating',splits=group,workers=[p.pid for p in workers],selection=selected['selected'])
        for p in workers:
            if p.wait():raise RuntimeError(f'Evaluation worker {p.pid} failed')
    status('complete',selection=selected['selected'])

if __name__=='__main__':
    try:main(int(sys.argv[1]))
    except Exception:status('failed',error=traceback.format_exc());raise
