"""Run depth ablations on seen data before one full unseen configuration."""
from pathlib import Path
import json,os,psutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');S=P/'public-text-query';O=P/'depth-seen-v1'
O.mkdir(exist_ok=True)
def status(phase,**fields):
    (O/'pipeline.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),**fields)))
def execute(scope,names):
    for script in ['visual_depth.py','depth_run.py']:
        workers=[]
        for gpu,name in enumerate(names):
            with (O/(scope+'-'+name+'-'+script+'.log')).open('w') as log:
                workers.append(subprocess.Popen([sys.executable,'-u',str(S/script),scope,name],cwd=S,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT))
        status('running',scope=scope,items=names,script=script,workers=[p.pid for p in workers])
        for p in workers:
            if p.wait():raise RuntimeError(f'Worker {p.pid} failed')
def main():
    status('waiting_for_target')
    while True:
        state=json.loads((P/'target-seen-v1/pipeline.json').read_text())
        if state['phase']=='complete':break
        if state['phase']=='failed':
            replay=json.loads((P/'softtoken-seen-v1/pipeline.json').read_text())
            owner=replay.get('pid')
            if not owner or not psutil.pid_exists(owner) or psutil.Process(owner).status()==psutil.STATUS_ZOMBIE:
                raise RuntimeError(state)
        time.sleep(10)
    execute('seen',['sketchy','tuberlin'])
    rows=[json.loads((O/(name+'.json')).read_text())['reports'] for name in ['sketchy','tuberlin']]
    scores={k:sum(row[k] for row in rows)/2 for k in rows[0]}
    selected=max(scores,key=lambda k:(scores[k],int(k)))
    (O/'selection.json').write_text(json.dumps(dict(selected=selected,seen_macro_mAP=scores,unseen_metrics_used=False)))
    for names in [['sketchy_1','sketchy_2'],['tuberlin']]:execute('full',names)
    status('complete',selected=selected)
if __name__=='__main__':
    try:main()
    except Exception:status('failed',error=traceback.format_exc());raise
