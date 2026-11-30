from pathlib import Path
import subprocess,sys,os,json
p=Path('/kaggle/working/clip-rank/two-mechanism-feasibility');r=p.parent/'tuberlin'
with open(r/'stage.log','w') as log:subprocess.run([sys.executable,'-u',str(p/'tu_stage.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
workers=[]
for gpu in (0,1):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with open(r/f'worker-{gpu}.log','w') as log:
        child=subprocess.Popen([sys.executable,'-u',str(p/'tu_cache.py'),str(gpu)],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=p)
    workers.append(child)
(r/'launch.json').write_text(json.dumps([dict(gpu=i,pid=x.pid) for i,x in enumerate(workers)]))
assert all(x.wait()==0 for x in workers)
(r/'complete.json').write_text(json.dumps(dict(complete=True)))
print('TU_CACHE_COMPLETE',flush=True)
