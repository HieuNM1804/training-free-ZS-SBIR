from pathlib import Path
import subprocess,sys,os,json,time
P=Path('/kaggle/working/clip-rank');O=P/'public-pool-hypotheses'
start=time.time()
while not all((P/'public-gallery-hypotheses'/(s+'.json')).exists() for s in ['sketchy_1','sketchy_2','tuberlin']):
 assert time.time()-start<1200,'previous evaluation incomplete'
 time.sleep(3)
jobs=[]
for gpu,args in enumerate([['sketchy_1'],['sketchy_2','tuberlin']]):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with open(O/('worker'+str(gpu)+'.log'),'w') as log:p=subprocess.Popen([sys.executable,'-u',str(O/'pool_run.py')]+args,stdout=log,stderr=subprocess.STDOUT,env=env)
 jobs.append(p)
(O/'worker-pids.json').write_text(json.dumps([p.pid for p in jobs]))
assert [p.wait() for p in jobs]==[0,0]
(O/'complete.json').write_text('{}')
