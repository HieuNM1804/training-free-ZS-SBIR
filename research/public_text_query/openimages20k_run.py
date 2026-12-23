"""Fixed 20k vocabulary ablation with exact full-split 601-concept control."""
from pathlib import Path
import hashlib,json,sys,time,torch
from frozen_rotation_query import FrozenRotationQuery
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from run_manifest import capture
P=Path('/kaggle/working/clip-rank');O=P/'rotation-openimages20k-full-v1'

@torch.inference_mode()
def run(split):
    started=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    pin=capture(O,split,__file__);official=protocol()
    build=json.loads((O/'construction.json').read_text());path=O/'constants.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==build['constants_sha256']
    constants=torch.load(path,map_location='cuda',weights_only=True)
    assert constants['atoms'].shape==(20000,512)
    q,g,ql,gl,coverage=load_split(split)
    assert (len(q),len(g))=={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}[split]
    old=P/'rotation-no-wordnet-full-v1'
    previous=json.loads((old/(split+'.json')).read_text());assert coverage==previous['coverage']
    reference=next(row for row in previous['results'] if row['residual']==0.0)
    construction=json.loads((old/'construction.json').read_text())
    assert hashlib.sha256((old/'constants.pt').read_bytes()).hexdigest()==construction['constants_sha256']
    control=FrozenRotationQuery(torch.load(old/'constants.pt',map_location='cuda',weights_only=True),0.0)(q)
    cap,cp,_,_=_retrieval_metrics(control,g,ql,gl,split)
    assert float(cap)==reference['mAP'] and float(cp)==reference['precision']
    model=FrozenRotationQuery(constants,0.0);query=model(q)
    assert torch.isfinite(query).all()
    alone=torch.cat([model(row[None]) for row in q[:17]])
    assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    ap,precision,k,p=_retrieval_metrics(query,g,ql,gl,split)
    report=dict(method='openimages20k_rotation128_top32_residual0',split=split,
        mAP=float(ap),precision=float(precision),map_k=k,p_k=p,queries=len(q),gallery=len(g),
        control_mAP=float(cap),control_precision=float(cp),delta_mAP=float(ap-cap),
        construction=build,coverage=coverage,protocol=official,source_bundle_sha256=pin,
        full_benchmark=True,control_metrics_exact=True,query_batch_independent=True,
        query_order_independent=True,gallery_input_to_method=False,labels_input_to_method=False,
        training=False,gradient=False,augmentation=False,prompt_ensemble=False,seconds=time.time()-started)
    torch.save(dict(text_queries=query.cpu()),O/(split+'-queries.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':run(sys.argv[1])
