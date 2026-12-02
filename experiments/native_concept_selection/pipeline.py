"""Run the preregistered text MMR experiment from an immutable source snapshot."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'native-concept-selection-v1';S=P/'native-concept-selection-source'

def state(phase,**fields):
    temp=O/'pipeline.tmp';temp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**fields),indent=2));temp.replace(O/'pipeline.json')

def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
    for path in S.iterdir():
        if path.is_file():shutil.copy2(path,snapshot/path.name)
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir() if p.is_file()}
    (O/'source-manifest.json').write_text(json.dumps(sources,indent=2))
    try:
        state('building_native_text_source',source=str(snapshot))
        with (O/'build.log').open('x') as log:
            subprocess.run([sys.executable,'-u',str(snapshot/'build.py')],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT,check=True)
        for batch in [[('sketchy_1','0'),('sketchy_2','1')],[('tuberlin','0')]]:
            jobs=[]
            for split,gpu in batch:
                with (O/(split+'.log')).open('x') as log:
                    job=subprocess.Popen([sys.executable,'-u',str(snapshot/'run.py'),split],cwd=snapshot,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
                jobs.append((split,job))
            state('running',workers={s:j.pid for s,j in jobs},source=str(snapshot))
            codes=[j.wait() for _,j in jobs];assert codes==[0]*len(jobs),codes
        rows=[json.loads((O/(s+'.json')).read_text()) for s in ['sketchy_1','sketchy_2','tuberlin']]
        (O/'comparison.json').write_text(json.dumps(dict(results=rows,configuration=json.loads((snapshot/'experiment.json').read_text())),indent=2))
        state('complete',source=str(snapshot))
    except Exception:
        state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
