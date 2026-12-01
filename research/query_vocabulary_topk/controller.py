from pathlib import Path
import subprocess,sys,os,json,time
P=Path('/kaggle/working/clip-rank');O=P/'query-vocabulary-topk'
def parallel(script,args,folder):
 children=[]
 for gpu,a in enumerate(args):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  with open(O/(folder+str(gpu)+'.log'),'w') as log:
   ch=subprocess.Popen([sys.executable,'-u',str(script)]+a,stdout=log,stderr=subprocess.STDOUT,env=env)
  children.append(ch)
 assert [ch.wait() for ch in children]==[0,0]
while not (P/'tuberlin/complete.json').exists():time.sleep(3)
parallel(P/'public-vocabulary-control/encode.py',[['drawing'],['photo']],'encode')
parallel(O/'run.py',[['sketchy_1','sketchy_2'],['tuberlin']],'worker')
(O/'complete.json').write_text(json.dumps({'complete':True}))
