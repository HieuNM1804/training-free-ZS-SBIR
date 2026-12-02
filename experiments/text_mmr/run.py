"""Fixed MMR hypothesis test on full KD-SBIR splits, with paired diagnostics."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'text-mmr-fixed-v1'
B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from selection import TextMMR
from diagnostics import per_query_metrics,describe

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split)
    reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert (len(q),len(g))==(reference['queries'],reference['gallery'])
    path=B/'constants.pt';checksum=hashlib.sha256(path.read_bytes()).hexdigest()
    assert checksum==json.loads((B/'config.json').read_text())['assets']['constants.pt']
    constants=torch.load(path,map_location='cuda',weights_only=True)
    baseline=load_model('cuda')(q)
    control,ids0,stats0=TextMMR(constants,1.0).inspect(q)
    assert torch.equal(control,baseline)
    method=TextMMR(constants,0.7);query,ids,stats=method.inspect(q)
    assert torch.allclose(query[:17],torch.cat([method(x[None]) for x in q[:17]]),atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],method(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    metric=per_query_metrics()
    a0,p0,mk,pk=metric(baseline,g,ql,gl,split)
    assert float(a0.mean())==reference['mAP'] and float(p0.mean())==reference['precision']
    a1,p1,_,_=metric(query,g,ql,gl,split)
    ap,precision,_,_=_retrieval_metrics(query,g,ql,gl,split)
    assert ap==a1.mean() and precision==p1.mean()
    result=dict(method='text_only_mmr_lambda0.7_k8_sum',split=split,mAP=float(ap),precision=float(precision),
        baseline_mAP=float(a0.mean()),delta_mAP=float(ap-a0.mean()),map_k=mk,p_k=pk,
        queries=len(q),gallery=len(g),coverage=coverage,protocol=official,constants_sha256=checksum,
        diagnostics=describe(stats0.cpu(),stats.cpu(),a0,a1),full_benchmark=True,official_evaluator=True,
        control_exact=True,query_batch_independent=True,query_order_independent=True,
        gallery_input_to_method=False,labels_input_to_method=False,training=False,gradient=False,
        vocabulary_size=601,k=8,softmax=False,wordnet=False,residual=0,lambda_fixed_before_evaluation=0.7,
        seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2))
    torch.save(dict(ids=ids.cpu(),baseline_ids=ids0.cpu(),statistics=stats.cpu(),baseline_statistics=stats0.cpu(),ap=a1,baseline_ap=a0),O/(split+'-diagnostics.pt'))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1])
