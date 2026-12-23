"""Snapshot source and evaluate paired variants on every prescribed split."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');S=P/'public-text-query';O=P/'rotation-openimages20k-full-v1'

def state(phase,**values):
    record=dict(phase=phase,pid=os.getpid(),updated=time.time(),**values)
    temp=O/'pipeline.tmp';temp.write_text(json.dumps(record,indent=2));temp.replace(O/'pipeline.json')

def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as lock:lock.write(str(os.getpid()))
    snapshot=O/('source-'+str(os.getpid()));snapshot.mkdir()
    for path in S.glob('*.py'):shutil.copy2(path,snapshot/path.name)
    sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.glob('*.py')}
    (O/'source-manifest.json').write_text(json.dumps(sources,indent=2))
    state('starting',source_directory=str(snapshot))
    try:
        state('building_text_constants',source_directory=str(snapshot))
        with (O/'construction.log').open('x') as log:
            subprocess.run([sys.executable,'-u',str(snapshot/'openimages20k_constants.py')],cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT,check=True)
        for batch in [[('sketchy_1','0'),('sketchy_2','1')],[('tuberlin','0')]]:
            jobs=[]
            for split,gpu in batch:
                with (O/(split+'.log')).open('x') as log:
                    job=subprocess.Popen([sys.executable,'-u',str(snapshot/'openimages20k_run.py'),split],
                        cwd=snapshot,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),
                        stdout=log,stderr=subprocess.STDOUT)
                jobs.append((split,job))
            state('running',workers={split:job.pid for split,job in jobs},source_directory=str(snapshot))
            failures=[]
            for split,job in jobs:
                code=job.wait()
                if code:failures.append((split,code))
            if failures:raise RuntimeError(f'Benchmark workers failed: {failures}')
        results=[json.loads((O/(s+'.json')).read_text()) for s in ['sketchy_1','sketchy_2','tuberlin']]
        (O/'comparison.json').write_text(json.dumps(dict(intervention='expand public Open Images vocabulary from 601 to 20000; final residual remains zero',
            hyperparameters_unchanged=True,geometry_recomputed=True,selection='user requested fixed ablation; no tuning',
            results=results,published_sota_reproduction=None),indent=2))
        state('complete',source_directory=str(snapshot))
    except Exception as exc:
        state('failed',error=str(exc),source_directory=str(snapshot))
        traceback.print_exc();raise

if __name__=='__main__':main()
