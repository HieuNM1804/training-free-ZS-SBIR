"""Full official evaluation of public-text-gated vocabulary expansion."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'anchor-slots-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from selection import ConditionalVocabulary

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split)
    source=P/'vocabulary-geometry-v1';path=source/'g601-v20000.pt'
    manifest=json.loads((source/'constants-manifest.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[path.name]
    model=ConditionalVocabulary(torch.load(path,map_location='cuda',weights_only=True))
    query,statistics=model.inspect(q)
    assert torch.allclose(query[:17],torch.cat([model(x[None]) for x in q[:17]]),atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    baseline=load_model('cuda')(q)
    a0,p0,mk,pk=_retrieval_metrics(baseline,g,ql,gl,split)
    ref=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert (len(q),len(g))==(ref['queries'],ref['gallery'])
    assert float(a0)==ref['mAP'] and float(p0)==ref['precision']
    ap,precision,_,_=_retrieval_metrics(query,g,ql,gl,split)
    result=dict(split=split,mAP=float(ap),precision=float(precision),map_k=mk,p_k=pk,
        baseline_mAP=float(a0),delta_mAP=float(ap-a0),queries=len(q),gallery=len(g),
        coverage=coverage,protocol=official,full_benchmark=True,official_evaluator=True,
        control_exact=True,calibration_words=601,candidate_words=20000,anchors=8,k=8,
        constants_sha256=manifest[path.name],training=False,gradients=False,augmentation=False,
        wordnet=False,softmax=False,final_residual=0,gallery_input_to_method=False,
        labels_input_to_method=False,query_batch_independent=True,query_order_independent=True,
        configuration_fixed_before_evaluation=True,one_candidate_per_anchor=True,diagnostic_names=['allowed_candidates','new_concept_fraction','baseline_top8_overlap'],
        diagnostic_means=statistics.mean(0).cpu().tolist(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1])
