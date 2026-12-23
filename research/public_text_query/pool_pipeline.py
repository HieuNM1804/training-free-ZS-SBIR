"""Collect original patch summaries, then evaluate only disjoint seen examples."""
from pathlib import Path
import json,os,subprocess,sys,traceback
P=Path('/kaggle/working/clip-rank');S=P/'public-text-query';O=P/'pool-seen-v1'
O.mkdir(exist_ok=True)
def state(phase,**fields):
    (O/'pipeline.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),**fields)))
def main():
    for script in ['visual_pool.py','pool_run.py']:
        workers=[]
        for gpu,dataset in enumerate(['sketchy','tuberlin']):
            args=['seen',dataset] if script=='visual_pool.py' else [dataset]
            with (O/(dataset+'-'+script+'.log')).open('w') as log:
                workers.append(subprocess.Popen([sys.executable,'-u',str(S/script),*args],cwd=S,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT))
        state('running',script=script,workers=[p.pid for p in workers])
        for p in workers:
            if p.wait():raise RuntimeError(f'Worker {p.pid} failed')
    records=[json.loads((O/(name+'.json')).read_text())['reports'] for name in ['sketchy','tuberlin']]
    scores={k:sum(r[k] for r in records)/2 for k in records[0]}
    best=max(scores,key=lambda name:(scores[name],name=='cls',name))
    lock=dict(selected=best,scores=scores,unseen_metrics_used=False)
    (O/'selection.json').write_text(json.dumps(lock,indent=2));state('complete',selection=lock)
if __name__=='__main__':
    try:main()
    except Exception:state('failed',error=traceback.format_exc());raise
