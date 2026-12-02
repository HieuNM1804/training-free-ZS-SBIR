"""Run all fixed diagnostic conditions from an immutable source snapshot."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'caption-counterfactual-v1';S=P/'caption-counterfactual-source'
def state(phase,**values):
    p=O/'pipeline.tmp';p.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**values),indent=2));p.replace(O/'pipeline.json')
def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
    for p in S.iterdir():
        if p.is_file():shutil.copy2(p,snapshot/p.name)
    (O/'source-manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()},indent=2))
    try:
        with (O/'build.log').open('x') as log:
            build=subprocess.Popen([sys.executable,'-u',str(snapshot/'build.py')],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT)
        state('building',workers={'build':build.pid},source=str(snapshot))
        assert build.wait()==0
        for batch in [[('sketchy_1',0),('sketchy_2',1)],[('tuberlin',0)]]:
            jobs=[]
            for split,gpu in batch:
                with (O/(split+'.log')).open('x') as log:
                    p=subprocess.Popen([sys.executable,'-u',str(snapshot/'run.py'),split],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
                jobs.append((split,p))
            state('running',workers={s:p.pid for s,p in jobs},source=str(snapshot))
            codes=[p.wait() for _,p in jobs];assert codes==[0]*len(jobs),codes
        state('complete',source=str(snapshot))
    except Exception:
        state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
