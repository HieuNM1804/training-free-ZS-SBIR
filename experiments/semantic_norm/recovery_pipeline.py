"""Rebuild lost native hidden-state caches, then resume the same fixed diagnostic."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');R=P/'runtime-recovery';S=P/'semantic-norm-source';O=P/'semantic-norm-v1'
def state(phase,**fields):
 p=R/'norm-recovery.tmp';p.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**fields),indent=2));p.replace(R/'norm-recovery.json')
def live(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.exists() and p.read_text().split(') ',1)[1].split()[0]!='Z'
def main():
 with (R/'norm-recovery.lock').open('x') as f:f.write(str(os.getpid()))
 source_recovery=json.loads((R/'session-recovery.json').read_text())
 assert source_recovery['phase']=='complete' and not live(source_recovery['pid'])
 try:
  for batch in [[('sketchy_1',0),('sketchy_2',1)],[('tuberlin',0)]]:
   jobs=[]
   for split,gpu in batch:
    with (R/(split+'-hidden.log')).open('x') as log:
     p=subprocess.Popen([sys.executable,'-u',str(S/'recover_hidden.py'),split],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
    jobs.append((split,p))
   state('hidden',workers={s:p.pid for s,p in jobs})
   codes=[p.wait() for _,p in jobs];assert codes==[0]*len(jobs),codes
  failed=json.loads((O/'pipeline.json').read_text())
  assert failed['phase']=='failed' and not live(failed['pid'])
  bootstrap=O/('bootstrap-'+str(failed['pid']));bootstrap.mkdir()
  for name in ['run.lock','pipeline.json','pipeline.log','run.log','source-manifest.json']:
   if (O/name).exists():(O/name).rename(bootstrap/name)
  with (O/'pipeline.log').open('x') as log:
   p=subprocess.Popen([sys.executable,'-u',str(S/'pipeline.py')],stdout=log,stderr=subprocess.STDOUT)
  state('diagnostic',worker=p.pid);assert p.wait()==0
  state('complete')
 except Exception:
  state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
