from pathlib import Path
import subprocess,sys,os,json
O=Path('/kaggle/working/clip-rank/text-context-consensus')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with open(O/'encode.log','w') as log:subprocess.run([sys.executable,'-u',str(O/'encode.py')],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
worker="import subprocess,sys\nfrom pathlib import Path\nO=Path('/kaggle/working/clip-rank/text-context-consensus')\nfor split in sys.argv[1:]:\n subprocess.run([sys.executable,'-u',str(O/'run.py'),'--split',split],check=True)\n"
(O/'worker.py').write_text(worker)
jobs=[]
for gpu,args in enumerate([['sketchy_1'],['sketchy_2','tuberlin']]):
 env['CUDA_VISIBLE_DEVICES']=str(gpu)
 with open(O/('worker'+str(gpu)+'.log'),'w') as log:p=subprocess.Popen([sys.executable,'-u',str(O/'worker.py')]+args,stdout=log,stderr=subprocess.STDOUT,env=env)
 jobs.append(p)
(O/'launch.json').write_text(json.dumps([p.pid for p in jobs]))
assert [p.wait() for p in jobs]==[0,0]
(O/'complete.json').write_text('{}')
