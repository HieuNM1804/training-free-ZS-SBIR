"""Full official evaluation of native pretrained CLIP confidence weights."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'concept-median-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from query_model import NativePosterior

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split)
    path=B/'constants.pt';config=json.loads((B/'config.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==config['assets']['constants.pt']
    constants=torch.load(path,map_location='cuda',weights_only=True)
    baseline=load_model('cuda')(q)
    construction=json.loads((O/'construction.json').read_text())
    assert hashlib.sha256((O/'source.pt').read_bytes()).hexdigest()==construction['source_sha256']
    model=NativePosterior(constants,torch.load(O/'source.pt',map_location='cuda',weights_only=True),construction['logit_scale'])
    query,stats=model.inspect(q)
    assert torch.allclose(query[:17],torch.cat([model(x[None]) for x in q[:17]]),atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    ap0,pr0,mk,pk=_retrieval_metrics(baseline,g,ql,gl,split)
    reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert (len(q),len(g))==(reference['queries'],reference['gallery'])
    assert float(ap0)==reference['mAP'] and float(pr0)==reference['precision']
    ap,pr,_,_=_retrieval_metrics(query,g,ql,gl,split)
    result=dict(split=split,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
        baseline_mAP=float(ap0),delta_mAP=float(ap-ap0),queries=len(q),gallery=len(g),coverage=coverage,
        protocol=official,full_benchmark=True,official_evaluator=True,control_exact=True,
        vocabulary_size=601,k=8,wordnet=False,softmax=True,residual=0,transport_weight=0.1,
        coefficient_mass=8,selection='native cosine with weighted geometric median of top8 targets',maximum_optimality_residual=model.maximum_residual,maximum_solver_iterations=model.maximum_iterations,construction=construction,
        training=False,gradients=False,augmentation=False,parameters_fixed_before_evaluation=True,
        gallery_input_to_method=False,labels_input_to_method=False,
        query_batch_independent=True,query_order_independent=True,
        diagnostic_names=['median_mean_distance','vertex_solution_fraction','weighted_distance_objective_drop'],
        diagnostic_means=stats.mean(0).cpu().tolist(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1])
