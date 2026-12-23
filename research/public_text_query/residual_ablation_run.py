"""Paired full-split ablation: change only the final sketch residual to zero."""
from pathlib import Path
import hashlib,json,sys,time,torch
from frozen_rotation_query import FrozenRotationQuery
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from run_manifest import capture
P=Path('/kaggle/working/clip-rank');O=P/'rotation-no-residual-full-v1'
EXPECTED='76b1a1e5c742dbaaa21494ce6aef34a97022cd6abead0a48901c1d0c71ec9f7c'

@torch.inference_mode()
def run(split):
    started=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    O.mkdir(exist_ok=True);pin=capture(O,split,__file__)
    protocol_hashes=protocol()
    path=P/'standalone-rotation-audit-v1/constants.pt'
    digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==EXPECTED
    constants=torch.load(path,map_location='cuda',weights_only=True)
    q,g,ql,gl,coverage=load_split(split)
    control=FrozenRotationQuery(constants)(q)
    saved_path=P/'text-rotationquery-full-v1'/(split+'-queries.pt')
    control_error=None
    if saved_path.exists():
        saved=torch.load(saved_path,weights_only=True)['text_queries']
        control_error=float((control.cpu()-saved).abs().max());assert control_error<2e-6
    model=FrozenRotationQuery(constants,sketch_residual_weight=0.0)
    query=model(q)
    assert torch.isfinite(query).all()
    assert torch.allclose(query.norm(dim=-1),torch.ones(len(query),device=query.device),atol=1e-6)
    alone=torch.cat([model(x[None]) for x in q[:17]])
    assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    cap,cp,k,p=_retrieval_metrics(control,g,ql,gl,split)
    prior=json.loads((P/'text-rotationquery-full-v1'/(split+'.json')).read_text())
    assert (len(q),len(g))=={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}[split]
    assert max(abs(float(cap)-prior['mAP']),abs(float(cp)-prior['precision']))<1e-6
    ap,precision,k,p=_retrieval_metrics(query,g,ql,gl,split)
    result=dict(method='rotationquery_128x0.1_no_final_sketch_residual',split=split,
        mAP=float(ap),precision=float(precision),map_k=k,p_k=p,queries=len(q),gallery=len(g),
        control_mAP=float(cap),control_precision=float(cp),delta_mAP=float(ap-cap),
        delta_precision=float(precision-cp),control_query_error=control_error,
        sketch_residual_weight=0.0,transport_weight=0.1,posterior_k=32,temperature=30,
        constants_sha256=digest,source_bundle_sha256=pin,protocol=protocol_hashes,
        coverage=coverage,full_benchmark=True,query_batch_independent=True,
        query_order_independent=True,gallery_input_to_method=False,labels_input_to_method=False,
        training=False,gradient=False,augmentation=False,prompt_ensemble=False,seconds=time.time()-started)
    torch.save(dict(text_queries=query.cpu()),O/(split+'-queries.pt'))
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':run(sys.argv[1])
