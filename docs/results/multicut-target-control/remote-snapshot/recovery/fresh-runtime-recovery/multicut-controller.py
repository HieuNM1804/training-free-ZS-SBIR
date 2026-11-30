from pathlib import Path
import json,os,subprocess,sys,time
import psutil
P=Path('/kaggle/working/clip-rank');R=P/'fresh-runtime-recovery';O=P/'multicut-target-control'
while not (P/'tuberlin/complete.json').exists():
    assert psutil.pid_exists(158) and psutil.Process(158).status()!=psutil.STATUS_ZOMBIE, 'TU recovery stopped without completion'
    time.sleep(3)
workers=[]
for gpu,splits in [(0,['sketchy_1','tuberlin']),(1,['sketchy_2'])]:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    code='''import subprocess,sys
from pathlib import Path
p=Path('/kaggle/working/clip-rank')
for split in sys.argv[1:]:
    subprocess.run([sys.executable,'-u',str(p/'fresh-runtime-recovery/dependencies.py'),split],check=True)
    subprocess.run([sys.executable,'-u',str(p/'multicut-target-control/run.py'),split],check=True,cwd=p/'multicut-target-control')
'''
    with open(O/f'worker-{gpu}.log','w') as log:
        child=subprocess.Popen([sys.executable,'-u','-c',code,*splits],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=R)
    workers.append(child)
(O/'launch.json').write_text(json.dumps([dict(gpu=i,pid=x.pid) for i,x in enumerate(workers)]))
codes=[x.wait() for x in workers]
assert codes==[0,0], codes
(O/'complete.json').write_text(json.dumps({'workers':[x.pid for x in workers],'completed':True}))
print('MULTICUT_COMPLETE',flush=True)
