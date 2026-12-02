"""Full factorial test of vocabulary size versus text-only calibration size."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'vocabulary-geometry-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from query_model import QueryModel

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split)
    reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert (len(q),len(g))==(reference['queries'],reference['gallery'])
    control=load_model('cuda')(q)
    manifest=json.loads((O/'constants-manifest.json').read_text());rows=[]
    for geometry in [601,20000]:
        for vocabulary in [601,20000]:
            path=O/f'g{geometry}-v{vocabulary}.pt'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[path.name]
            model=QueryModel(torch.load(path,map_location='cuda',weights_only=True))
            query=model(q)
            assert torch.allclose(query[:17],torch.cat([model(x[None]) for x in q[:17]]),atol=1e-6,rtol=1e-6)
            assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
            ap,pr,mk,pk=_retrieval_metrics(query,g,ql,gl,split)
            if geometry==vocabulary==601:
                assert torch.allclose(query,control,atol=2e-6,rtol=2e-6)
                assert abs(float(ap)-reference['mAP'])<2e-6
                assert abs(float(pr)-reference['precision'])<2e-6
            row=dict(calibration_words=geometry,candidate_words=vocabulary,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk)
            rows.append(row);print('FACTORIAL_RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,results=rows,queries=len(q),gallery=len(g),coverage=coverage,protocol=official,
        full_benchmark=True,official_evaluator=True,k=8,softmax=False,wordnet=False,final_residual=0,
        training=False,gradients=False,augmentation=False,gallery_input_to_method=False,
        labels_input_to_method=False,query_batch_independent=True,query_order_independent=True,
        configuration_fixed_before_evaluation=True,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1])
