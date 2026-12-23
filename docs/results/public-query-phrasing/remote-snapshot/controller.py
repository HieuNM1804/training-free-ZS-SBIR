from pathlib import Path
import subprocess,sys,os,json
O=Path('/kaggle/working/clip-rank/public-query-phrasing')
def parallel(script,args,tag):
 jobs=[]
 for gpu,a in enumerate(args):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  with open(O/(tag+str(gpu)+'.log'),'w') as log:p=subprocess.Popen([sys.executable,'-u',str(O/script)]+a,stdout=log,stderr=subprocess.STDOUT,env=env)
  jobs.append(p)
 (O/(tag+'-pids.json')).write_text(json.dumps([p.pid for p in jobs]))
 assert [p.wait() for p in jobs]==[0,0]
worker="import subprocess,sys\nfrom pathlib import Path\nO=Path('/kaggle/working/clip-rank/public-query-phrasing')\nfor role in sys.argv[1:]:subprocess.run([sys.executable,'-u',str(O/'encode_phrasing.py'),role],check=True)\n"
(O/'encode_worker.py').write_text(worker)
parallel('encode_worker.py',[['sketch','simple'],['doodle','object']],'encode')
parallel('phrasing_run.py',[['sketchy_1'],['sketchy_2','tuberlin']],'worker')
(O/'complete.json').write_text('{}')
