"""Run a frozen factorial after the current GPU diagnostic has completed."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'caption-context-selection-v1';S=P/'caption-context-selection-source'
def state(phase,**fields):
 p=O/'pipeline.tmp';p.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**fields),indent=2));p.replace(O/'pipeline.json')
def main():
 O.mkdir(exist_ok=True)
 with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
 snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
 for p in S.iterdir():
  if p.is_file():shutil.copy2(p,snapshot/p.name)
 (O/'source-manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()},indent=2))
 try:
  while True:
   predecessor=json.loads((P/'cls-redistribution-full-v1/pipeline.json').read_text())
   proc=Path('/proc')/str(predecessor['pid'])/'stat'
   if predecessor['phase']=='complete' and (not proc.exists() or proc.read_text().split()[2]=='Z'):break
   assert predecessor['phase']!='failed',predecessor
   assert proc.exists() and proc.read_text().split()[2]!='Z',predecessor
   state('waiting_for_predecessor',predecessor_pid=predecessor['pid'],source=str(snapshot));time.sleep(15)
  for batch in [[('sketchy_1',0),('sketchy_2',1)],[('tuberlin',0)]]:
   jobs=[]
   for split,gpu in batch:
    with (O/(split+'.log')).open('x') as log:
     worker=subprocess.Popen([sys.executable,'-u',str(snapshot/'run.py'),split],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
    jobs.append((split,worker))
   state('running',workers={s:w.pid for s,w in jobs},source=str(snapshot))
   codes=[p.wait() for _,p in jobs];assert codes==[0]*len(jobs),codes
  state('complete',source=str(snapshot))
 except Exception:
  state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
