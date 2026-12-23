"""Run every assigned k with the unmodified KD-SBIR evaluator."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback,torch
from original_data import load_split,_retrieval_metrics
from sum_rotation_query import SumRotationQuery
from ablation_protocol import protocol
from run_manifest import capture
P=Path('/kaggle/working/clip-rank');O=P/'unweighted-sum-full-matrix-v1'

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

@torch.inference_mode()
def main(worker):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();source=capture(O,'worker-'+worker,__file__)
    old=P/'rotation-no-wordnet-full-v1';build=json.loads((old/'construction.json').read_text())
    checksum=hashlib.sha256((old/'constants.pt').read_bytes()).hexdigest()
    assert checksum==build['constants_sha256']
    constants=torch.load(old/'constants.pt',map_location='cuda',weights_only=True)
    cache={};tasks=json.loads((O/'tasks.json').read_text())
    for task in tasks:
        assert not list((O/'errors').glob('*.json')),'Another worker failed'
        key=task['id'];claim=O/'claims'/key
        try:claim.mkdir()
        except FileExistsError:continue
        write(claim/'owner.json',dict(worker=worker,pid=os.getpid(),task=task))
        try:
            start=time.time();split=task['split'];k=task['k']
            if split not in cache:cache[split]=load_split(split)
            q,g,ql,gl,coverage=cache[split]
            assert (len(q),len(g))=={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}[split]
            model=SumRotationQuery(constants,k=k);query=model(q)
            single=torch.cat([model(x[None]) for x in q[:17]])
            assert torch.allclose(query[:17],single,atol=1e-6,rtol=1e-6)
            assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
            assert torch.isfinite(query).all()
            ap,pr,mk,pk=_retrieval_metrics(query,g,ql,gl,split)
            row=dict(**task,beta=None,softmax=False,aggregation='unweighted_sum',weight_per_selected_concept=1.0,divide_by_k=False,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
                queries=len(q),gallery=len(g),coverage=coverage,protocol=official,
                constants_sha256=checksum,source_bundle_sha256=source,
                evaluator='unmodified_KD_SBIR',full_benchmark=True,fresh_evaluation=True,
                vocabulary_size=601,wordnet_used=False,sketch_residual_weight=0.0,
                transport_weight=0.1,text_weight=0.9,training=False,gradient=False,augmentation=False,
                query_batch_independent=True,gallery_input_to_method=False,
                labels_input_to_method=False,unseen_evaluation=True,strict_zero_shot=False,
                seconds=time.time()-start)
            write(O/'results'/(key+'.json'),row);print(json.dumps(row),flush=True)
        except Exception:
            write(O/'errors'/(key+'.json'),dict(task=task,error=traceback.format_exc()));raise
if __name__=='__main__':main(sys.argv[1])
