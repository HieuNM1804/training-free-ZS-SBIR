"""Snapshot one read-only diagnostic and wait for its Kaggle worker."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'visual-response-calibration-v1';S=P/'visual-response-calibration-source'
def state(phase,**extra):
 p=O/'pipeline.tmp';p.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**extra),indent=2));p.replace(O/'pipeline.json')
def main():
 O.mkdir(exist_ok=True)
 with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
 snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
 for p in S.iterdir():
  if p.is_file():shutil.copy2(p,snapshot/p.name)
 (O/'source-manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()},indent=2))
 try:
  with (O/'run.log').open('x') as log:
   worker=subprocess.Popen([sys.executable,'-u',str(snapshot/'run.py')],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT)
  state('running',worker=worker.pid,source=str(snapshot))
  code=worker.wait();assert code==0,code
  state('complete',source=str(snapshot))
 except Exception:
  state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
