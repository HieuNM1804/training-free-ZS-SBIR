"""Evaluate assigned configurations on complete unseen splits; no training."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback,torch
from tuned_rotation_query import TunedRotationQuery
from original_data import load_split,_retrieval_metrics
from kd_fast_search_eval import evaluate
from ablation_protocol import protocol
P=Path('/kaggle/working/clip-rank');O=P/'unseen-tuning-601-v3'

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

@torch.inference_mode()
def main(stage):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();old=P/'rotation-no-wordnet-full-v1'
    build=json.loads((old/'construction.json').read_text());f=old/'constants.pt'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==build['constants_sha256']
    constants=torch.load(f,map_location='cuda',weights_only=True)
    tasks=json.loads((O/f'tasks-{stage}.json').read_text());cache={};validated=set()
    for task in tasks:
        assert not any((O/'errors').glob('*.json')),'A worker reported an error'
        key=task['id'];claim=O/'claims'/key
        try:claim.mkdir()
        except FileExistsError:continue
        began=time.time();split=task['split']
        write(claim/'owner.json',dict(pid=os.getpid(),task=task))
        try:
            if split not in cache:cache[split]=load_split(split)
            q,g,ql,gl,coverage=cache[split]
            assert (len(q),len(g))=={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}[split]
            model=TunedRotationQuery(constants,task['k'],task['beta']);query=model(q)
            ap,pr,mk,pk=evaluate(query,g,ql,gl,split)
            if split not in validated:
                a,b,_,_=_retrieval_metrics(query[:32],g,ql[:32],gl,split)
                c,d,_,_=evaluate(query[:32],g,ql[:32],gl,split)
                assert abs(float(a-c))<5e-4 and abs(float(b-d))<5e-4
                validated.add(split)
            if task['k']==32 and task['beta']==30:
                prior=json.loads((old/(split+'.json')).read_text())
                baseline=next(row for row in prior['results'] if row['residual']==0)
                assert abs(float(ap)-baseline['mAP'])<1e-4 and abs(float(pr)-baseline['precision'])<1e-4
            row=dict(**task,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
                queries=len(q),gallery=len(g),coverage=coverage,protocol=official,
                constants_sha256=build['constants_sha256'],full_benchmark=True,search_evaluator='matrix_cosine_gpu_sort_floating_point_approximation',
                unseen_labels_used_for_selection=True,strict_zero_shot=False,
                training=False,gradient=False,seconds=time.time()-began)
            write(O/'results'/(key+'.json'),row);print(json.dumps(row),flush=True)
        except Exception:
            write(O/'errors'/(key+'.json'),dict(task=task,error=traceback.format_exc()));raise

if __name__=='__main__':main(int(sys.argv[1]))
