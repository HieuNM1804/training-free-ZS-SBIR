"""Full paired vocabulary ablation, using fixed settings and raw RGB features."""
from pathlib import Path
import hashlib,json,sys,time,torch
from frozen_rotation_query import FrozenRotationQuery
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from run_manifest import capture
P=Path('/kaggle/working/clip-rank');O=P/'rotation-no-wordnet-full-v1'

@torch.inference_mode()
def run(split):
    started=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    pin=capture(O,split,__file__);official=protocol()
    build=json.loads((O/'construction.json').read_text())
    path=O/'constants.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==build['constants_sha256']
    constants=torch.load(path,map_location='cuda',weights_only=True)
    q,g,ql,gl,coverage=load_split(split)
    assert (len(q),len(g))=={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}[split]
    previous=json.loads((P/'rotation-no-residual-full-v1'/(split+'.json')).read_text())
    assert coverage==previous['coverage']
    path=P/'standalone-rotation-audit-v1/constants.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='76b1a1e5c742dbaaa21494ce6aef34a97022cd6abead0a48901c1d0c71ec9f7c'
    control=FrozenRotationQuery(torch.load(path,map_location='cuda',weights_only=True))(q)
    cap,cp,_,_=_retrieval_metrics(control,g,ql,gl,split)
    assert float(cap)==previous['control_mAP'] and float(cp)==previous['control_precision']
    rows=[]
    for residual in [0.0,0.1]:
        model=FrozenRotationQuery(constants,sketch_residual_weight=residual);query=model(q)
        alone=torch.cat([model(row[None]) for row in q[:17]])
        assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
        assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
        ap,pr,k,p=_retrieval_metrics(query,g,ql,gl,split)
        before=previous['mAP'] if residual==0 else previous['control_mAP']
        rows.append(dict(residual=residual,mAP=float(ap),precision=float(pr),map_k=k,p_k=p,
            control_mAP=before,delta_mAP=float(ap)-before))
        torch.save(dict(text_queries=query.cpu()),O/(split+f'-r{residual}-queries.pt'))
    report=dict(method='rotationquery_128x0.1_without_wordnet',split=split,
        queries=len(q),gallery=len(g),coverage=coverage,results=rows,construction=build,
        protocol=official,source_bundle_sha256=pin,full_benchmark=True,
        control_metrics_exact=True,query_batch_independent=True,query_order_independent=True,
        gallery_input_to_method=False,labels_input_to_method=False,training=False,gradient=False,
        augmentation=False,prompt_ensemble=False,seconds=time.time()-started)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':run(sys.argv[1])
