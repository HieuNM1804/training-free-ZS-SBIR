from pathlib import Path
import json, os, subprocess, sys, time
import psutil

P=Path('/kaggle/working/clip-rank')
R=P/'fresh-runtime-recovery'
T=P/'tuberlin'
T.mkdir(exist_ok=True)
with open(T/'stage.log','w') as log:
    stage=subprocess.Popen([sys.executable,'-u',str(R/'tu_stage.py')],stdout=log,stderr=subprocess.STDOUT,cwd=R)
(R/'stage-launch.json').write_text(json.dumps({'pid':stage.pid}))
assert stage.wait()==0, 'TU staging failed'
while not (P/'runtime-recovery/recovery-complete.json').exists():
    assert psutil.pid_exists(124) and psutil.Process(124).status()!=psutil.STATUS_ZOMBIE, 'Sketchy recovery ended without completion'
    time.sleep(3)
workers=[]
for gpu in (0,1):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with open(T/f'worker-{gpu}.log','w') as log:
        child=subprocess.Popen([sys.executable,'-u',str(R/'tu_cache.py'),str(gpu)],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=R)
    workers.append(child)
(T/'launch.json').write_text(json.dumps([dict(gpu=i,pid=x.pid) for i,x in enumerate(workers)]))
codes=[x.wait() for x in workers]
assert codes==[0,0], codes
(T/'complete.json').write_text(json.dumps({'complete':True,'workers':[x.pid for x in workers]}))
print('TU_CACHE_COMPLETE',flush=True)
