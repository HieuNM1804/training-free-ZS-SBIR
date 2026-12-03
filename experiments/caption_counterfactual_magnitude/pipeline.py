"""Recover the fixed public bank, then run the preregistered magnitude audit."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'caption-counterfactual-magnitude-v1';S=P/'caption-counterfactual-magnitude-source'
def state(phase,**fields):
 p=O/'pipeline.tmp';p.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**fields),indent=2));p.replace(O/'pipeline.json')
def job(script,log,args=(),gpu=0):
 with log.open('x') as stream:
  return subprocess.Popen([sys.executable,'-u',str(script),*args],cwd=script.parent,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=stream,stderr=subprocess.STDOUT)
def main():
 O.mkdir(exist_ok=True)
 with (O/'run.lock').open('x') as lock:lock.write(str(os.getpid()))
 snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
 for p in S.iterdir():
  if p.is_file():shutil.copy2(p,snapshot/p.name)
 (O/'source-manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()},indent=2))
 try:
  while True:
   recovery=json.loads((P/'runtime-recovery/session-recovery.json').read_text())
   if recovery['phase']=='complete':break
   assert recovery['phase']!='failed',recovery
   proc=Path('/proc')/str(recovery['pid'])/'stat'
   assert proc.exists() and proc.read_text().split()[2]!='Z',recovery
   state('waiting_for_cache',recovery=recovery,source=str(snapshot));time.sleep(15)
  (O/'recovery-state.json').write_text(json.dumps(recovery,indent=2))
  context=P/'caption-context-v1';context.mkdir(exist_ok=True)
  assert not (context/'caption-bank.pt').exists()
  worker=job(P/'caption-context-source/build.py',O/'public-bank-recovery.log')
  state('recovering_public_bank',workers={'public_bank':worker.pid},source=str(snapshot));assert worker.wait()==0
  worker=job(snapshot/'build.py',O/'build.log')
  state('building',workers={'magnitude_bank':worker.pid},source=str(snapshot));assert worker.wait()==0
  for batch in [[('sketchy_1',0),('sketchy_2',1)],[('tuberlin',0)]]:
   jobs=[(split,job(snapshot/'run.py',O/(split+'.log'),[split],gpu)) for split,gpu in batch]
   state('running',workers={s:p.pid for s,p in jobs},source=str(snapshot))
   codes=[p.wait() for _,p in jobs];assert codes==[0]*len(jobs),codes
  state('complete',source=str(snapshot))
 except Exception:
  state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
