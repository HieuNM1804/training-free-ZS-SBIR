"""Immutable single-worker experiment snapshot with explicit terminal status."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'soft-text-input-v1';S=P/'soft-text-input-source'

def state(phase,**extra):
    f=O/'pipeline.tmp';f.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**extra),indent=2));f.replace(O/'pipeline.json')

def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
    for f in S.iterdir():
        if f.is_file():shutil.copy2(f,snapshot/f.name)
    (O/'source-manifest.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.iterdir()},indent=2))
    try:
        with (O/'worker.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'-u',str(snapshot/'run.py')],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT)
        state('running',worker=p.pid,source=str(snapshot));assert p.wait()==0
        state('complete',source=str(snapshot))
    except Exception:
        state('failed',error=traceback.format_exc());raise

if __name__=='__main__':main()
