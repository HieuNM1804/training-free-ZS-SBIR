"""Verify standalone inference against saved full-benchmark query vectors."""
from pathlib import Path
import json,sys,torch
from text_encoder import FrozenTextEncoder,EXPECTED
from frozen_text_query import FrozenTextQuery
from original_data import load_split,_retrieval_metrics
from text_top1_run import protocol
P=Path('/kaggle/working/clip-rank')

@torch.inference_mode()
def run(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    words=json.loads((P/'words.json').read_text());encoder=FrozenTextEncoder()
    model=FrozenTextQuery(encoder.encode(['a sketch of a '+w+'.' for w in words]),
                          encoder.encode(['a photo of a '+w+'.' for w in words]))
    q,g,ql,gl,coverage=load_split(split);query=model(q)
    saved=torch.load(P/'text-refined-full-v1'/(split+'-queries.pt'),weights_only=True)['text_queries']
    error=float((query.cpu()-saved).abs().max());assert error<2e-6,error
    singleton=torch.cat([model(x[None]) for x in q[:17]])
    assert torch.allclose(query[:17],singleton,atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    ap,precision,k,p=_retrieval_metrics(query,g,ql,gl,split)
    earlier=json.loads((P/'text-refined-full-v1'/(split+'.json')).read_text())
    metric_error=max(abs(float(ap)-earlier['mAP']),abs(float(precision)-earlier['precision']))
    assert metric_error<1e-6,metric_error
    encoder.verify();out=P/'standalone-text-audit-v1';out.mkdir(exist_ok=True)
    result=dict(split=split,queries=len(q),gallery=len(g),mAP=float(ap),precision=float(precision),
        map_k=k,p_k=p,query_max_error=error,metric_max_error=metric_error,full_benchmark=True,
        coverage=coverage,protocol=protocol(),checkpoint=EXPECTED,configuration=model.configuration,
        gallery_input_to_method=False,labels_input_to_method=False,query_order_independent=True,
        query_batch_independent=True,training=False,gradient=False,augmentation=False)
    (out/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':run(sys.argv[1])
