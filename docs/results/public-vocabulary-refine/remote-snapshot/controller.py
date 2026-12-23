from pathlib import Path
import subprocess,sys,os,json,time
P=Path('/kaggle/working/clip-rank');O=P/'public-vocabulary-refine'
start=time.time()
while not (P/'public-hypothesis-depth/complete.json').exists():
 assert time.time()-start<1800,'depth evaluation incomplete'
 time.sleep(3)
jobs=[]
for gpu,args in enumerate([['sketchy_1'],['sketchy_2','tuberlin']]):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with open(O/('worker'+str(gpu)+'.log'),'w') as log:p=subprocess.Popen([sys.executable,'-u',str(O/'refinement_run.py')]+args,stdout=log,stderr=subprocess.STDOUT,env=env)
 jobs.append(p)
(O/'worker-pids.json').write_text(json.dumps([p.pid for p in jobs]))
assert [p.wait() for p in jobs]==[0,0]
(O/'complete.json').write_text('{}')
