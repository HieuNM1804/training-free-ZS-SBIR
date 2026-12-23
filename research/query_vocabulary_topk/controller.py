from pathlib import Path
import subprocess,sys,os,json
P=Path('/kaggle/working/clip-rank');O=P/'query-vocabulary-topk-full'
children=[]
for gpu,args in enumerate([['sketchy_1'],['sketchy_2','tuberlin']]):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with open(O/('worker'+str(gpu)+'.log'),'w') as log:
  child=subprocess.Popen([sys.executable,'-u',str(O/'run.py')]+args,stdout=log,stderr=subprocess.STDOUT,env=env)
 children.append(child)
(O/'launch.json').write_text(json.dumps([{'gpu':i,'pid':p.pid} for i,p in enumerate(children)]))
assert [p.wait() for p in children]==[0,0]
(O/'complete.json').write_text(json.dumps({'complete':True}))