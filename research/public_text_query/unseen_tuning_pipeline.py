"""Two GPU workers, complete unseen grid, immutable source and final replay."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time,traceback
from unseen_tuning_search import tasks,select,KS,BETAS
P=Path('/kaggle/working/clip-rank');O=P/'unseen-tuning-601-v3'

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def state(phase,**values):write(O/'pipeline.json',dict(pid=os.getpid(),phase=phase,time=time.time(),**values))

def rows():return [json.loads(p.read_text()) for p in sorted((O/'results').glob('*.json'))]

def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    for name in ['claims','results','errors']:(O/name).mkdir()
    source=O/('source-'+str(os.getpid()));source.mkdir()
    for p in (P/'public-text-query').glob('*.py'):shutil.copy2(p,source/p.name)
    write(O/'source-manifest.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')})
    write(O/'search-plan.json',dict(k_values=KS,coarse_beta_values=BETAS,refinement_rounds=2,
        refinement='geometric midpoint on either side of best beta per split and k; halve or double at boundary',
        beta_limits=[0.25,512],search_evaluator='matrix cosine plus GPU sort; final candidates scored by original evaluator',exact_replay_top_candidates=3,exact_replay_map_margin=0.0002,objective='KD-SBIR mean AP per split',tie_break='precision, lower k, closer beta to 30, lower beta',
        all_queries=True,all_gallery=True,vocabulary=601,wordnet=False,residual=0,
        training=False,gradients=False,unseen_labels_used_for_selection=True,strict_zero_shot=False))
    try:
        for stage in range(3):
            jobspec=tasks(stage,rows());write(O/f'tasks-{stage}.json',jobspec)
            jobs=[]
            for gpu in ['0','1']:
                with (O/f'stage{stage}-gpu{gpu}.log').open('x') as log:
                    job=subprocess.Popen([sys.executable,'-u',str(source/'unseen_tuning_worker.py'),str(stage)],cwd=source,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
                jobs.append(job)
            state('searching',stage=stage,task_count=len(jobspec),workers=[j.pid for j in jobs],source=str(source))
            codes=[j.wait() for j in jobs]
            assert codes==[0,0],codes
            assert all((O/'results'/(t['id']+'.json')).exists() for t in jobspec)
            write(O/f'stage{stage}-best.json',select(rows()))
        write(O/'search-selection.json',select(rows()));state('official_replay',source=str(source))
        with (O/'replay.log').open('x') as log:
            subprocess.run([sys.executable,'-u',str(source/'unseen_tuning_replay.py')],cwd=source,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT,check=True)
        state('complete',configurations=len(rows()),source=str(source))
    except Exception:
        state('failed',error=traceback.format_exc());raise

if __name__=='__main__':main()
