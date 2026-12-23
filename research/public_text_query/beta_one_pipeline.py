"""Immutable source, original evaluator, separate no-scale diagnostic results."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'beta-one-k-search-v1'

def state(phase,**fields):
    temp=O/'pipeline.tmp';temp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**fields),indent=2))
    temp.replace(O/'pipeline.json')

def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    source=O/('source-'+str(os.getpid()));source.mkdir()
    for p in (P/'public-text-query').glob('*.py'):shutil.copy2(p,source/p.name)
    (O/'source-manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')},indent=2))
    try:
        for batch in [[('sketchy_1','0'),('sketchy_2','1')],[('tuberlin','0')]]:
            jobs=[]
            for split,gpu in batch:
                with (O/(split+'.log')).open('x') as log:
                    job=subprocess.Popen([sys.executable,'-u',str(source/'beta_one_replay.py'),split],cwd=source,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
                jobs.append((split,job))
            state('official_replay',workers={s:j.pid for s,j in jobs},source=str(source))
            codes=[j.wait() for _,j in jobs];assert codes==[0]*len(jobs),codes
        results=[json.loads((O/(s+'.json')).read_text()) for s in ['sketchy_1','sketchy_2','tuberlin']]
        (O/'comparison.json').write_text(json.dumps(dict(method='601 concepts, no WordNet, final residual zero, softmax of cosine without multiplier',beta=1,k_values=[2,4,8,16,32,64,128],results=results,selection_uses_unseen_labels=True,strict_zero_shot=False,published_sota_reproduction=None),indent=2))
        state('complete',source=str(source))
    except Exception:
        state('failed',error=traceback.format_exc());raise

if __name__=='__main__':main()
