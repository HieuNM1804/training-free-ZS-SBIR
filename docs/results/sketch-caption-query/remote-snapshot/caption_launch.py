from pathlib import Path
import subprocess,sys,os,time,json
P=Path('/kaggle/working/clip-rank');O=P/'sketch-caption-query'
start=time.time()
while not (P/'sketch-text-query/complete.json').exists():
 assert time.time()-start<1800,'sentence experiment incomplete'
 time.sleep(3)
def parallel(script,args,name):
 jobs=[]
 for gpu,a in enumerate(args):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  with open(O/(name+str(gpu)+'.log'),'w') as log:p=subprocess.Popen([sys.executable,'-u',str(O/script)]+a,stdout=log,stderr=subprocess.STDOUT,env=env)
  jobs.append(p)
 (O/(name+'-pids.json')).write_text(json.dumps([p.pid for p in jobs]))
 assert [p.wait() for p in jobs]==[0,0]
parallel('captions.py',[['drawing'],['photo']],'encode')
parallel('caption_run.py',[['sketchy_1'],['sketchy_2','tuberlin']],'worker')
(O/'complete.json').write_text('{}')
