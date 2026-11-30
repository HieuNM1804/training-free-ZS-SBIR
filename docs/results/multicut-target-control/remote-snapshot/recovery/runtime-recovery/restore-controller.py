from pathlib import Path
import subprocess,sys,os,json
p=Path('/kaggle/working/clip-rank');r=p/'runtime-recovery'
with open(r/'stage.log','w') as log:
    subprocess.run([sys.executable,'-u',str(r/'stage.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
workers=[]
for gpu in (0,1):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with open(r/f'worker-{gpu}.log','w') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(r/'rebuild.py'),str(gpu)],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=p)
    workers.append(proc)
(r/'launch.json').write_text(json.dumps([dict(gpu=i,pid=x.pid) for i,x in enumerate(workers)]))
assert all(x.wait()==0 for x in workers)
(r/'recovery-complete.json').write_text(json.dumps(dict(workers=[x.pid for x in workers])))
print('RECOVERY_COMPLETE',flush=True)