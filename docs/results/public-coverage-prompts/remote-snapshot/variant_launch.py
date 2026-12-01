from pathlib import Path
import subprocess,sys,os,json
O=Path('/kaggle/working/clip-rank/public-coverage-prompts')
def parallel(script,args,tag):
 jobs=[]
 for gpu,a in enumerate(args):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  with open(O/(tag+str(gpu)+'.log'),'w') as log:p=subprocess.Popen([sys.executable,'-u',str(O/script)]+a,stdout=log,stderr=subprocess.STDOUT,env=env)
  jobs.append(p)
 (O/(tag+'-pids.json')).write_text(json.dumps([p.pid for p in jobs]))
 assert [p.wait() for p in jobs]==[0,0]
parallel('encode_variant.py',[['line'],['bw']],'encode')
parallel('variant_run.py',[['sketchy_1'],['sketchy_2','tuberlin']],'worker')
(O/'complete.json').write_text('{}')
