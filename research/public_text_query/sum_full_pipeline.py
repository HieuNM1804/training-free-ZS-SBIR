"""Evaluate all 24 cells freshly with the original evaluator and export matrices."""
from pathlib import Path
import csv,hashlib,json,os,shutil,subprocess,sys,time,traceback
P=Path('/kaggle/working/clip-rank');O=P/'unweighted-sum-full-matrix-v1'
KS=[1,2,4,8,16,32,64,128];SPLITS=['sketchy_1','sketchy_2','tuberlin']

def state(phase,**fields):
    temp=O/'pipeline.tmp';temp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),time=time.time(),**fields),indent=2));temp.replace(O/'pipeline.json')

def main():
    O.mkdir(exist_ok=True)
    with (O/'run.lock').open('x') as f:f.write(str(os.getpid()))
    for name in ['claims','results','errors']:(O/name).mkdir()
    source=O/('source-'+str(os.getpid()));source.mkdir()
    for p in (P/'public-text-query').glob('*.py'):shutil.copy2(p,source/p.name)
    (O/'source-manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')},indent=2))
    tasks=[dict(id=f'{s}-k{k}',split=s,k=k) for s in SPLITS for k in KS]
    (O/'tasks.json').write_text(json.dumps(tasks,indent=2))
    try:
        jobs=[]
        for gpu in ['0','1']:
            with (O/f'worker-{gpu}.log').open('x') as log:
                job=subprocess.Popen([sys.executable,'-u',str(source/'sum_full_worker.py'),gpu],cwd=source,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
            jobs.append(job)
        state('running_all_24_official_evaluations',workers=[j.pid for j in jobs],source=str(source))
        codes=[j.wait() for j in jobs];assert codes==[0,0],codes
        rows=[json.loads((O/'results'/(t['id']+'.json')).read_text()) for t in tasks]
        assert len(rows)==24 and all(r['evaluator']=='unmodified_KD_SBIR' for r in rows)
        for metric in ['mAP','precision']:
            with (O/(metric+'-matrix-percent.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['k']+SPLITS);writer.writeheader()
                for k in KS:writer.writerow(dict(k=k,**{s:100*next(r[metric] for r in rows if r['split']==s and r['k']==k) for s in SPLITS}))
        report=dict(method='601 concepts, unweighted sum of k text embeddings, no WordNet, final residual zero',beta=None,softmax=False,divide_by_k=False,k_values=KS,
            results=rows,all_cells_original_evaluator=True,all_cells_full_benchmark=True,
            strict_zero_shot=False,published_sota_reproduction=None)
        (O/'comparison.json').write_text(json.dumps(report,indent=2));state('complete',evaluated=24,source=str(source))
    except Exception:
        state('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
