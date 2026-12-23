"""Full canonical replay of independently exported frozen text-query constants."""
from pathlib import Path
import hashlib,json,sys,torch
from text_encoder import FrozenTextEncoder,EXPECTED
from text_rotation_query import TextRotationQuery
from frozen_rotation_query import FrozenRotationQuery
from original_data import load_split,_retrieval_metrics
from text_top1_run import protocol
from run_manifest import capture
P=Path('/kaggle/working/clip-rank');O=P/'standalone-rotation-audit-v1'

@torch.inference_mode()
def run(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    O.mkdir(exist_ok=True);pin=capture(O,split,__file__)
    encoder=FrozenTextEncoder();words=json.loads((P/'words.json').read_text())
    reference=TextRotationQuery(encoder,words,minimum=30,geometry='joint_4x1x2',
        spectral='spectral_0.25x0.1',target_choice='target_1.0x0.1',fusion='targetfusion_semantic0.1',
        common_geometry='commongeometry_1x0')
    domain,common,ib,iscale,atoms=reference.input_geometry
    target,ob,oscale=reference.output_geometry
    constants=dict(domain=domain,common=common,input_basis=ib,input_scale=iscale,atoms=atoms,
        target=target,output_basis=ob,output_scale=oscale,
        rotation_left=reference.left[:,:128],rotation_right=reference.right[:128])
    model=FrozenRotationQuery(constants)
    q,g,ql,gl,coverage=load_split(split);query=model(q)
    saved=torch.load(P/'text-rotationquery-full-v1'/(split+'-queries.pt'),weights_only=True)['text_queries']
    error=float((query.cpu()-saved).abs().max());assert error<2e-6,error
    alone=torch.cat([model(x[None]) for x in q[:17]])
    assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    ap,precision,k,p=_retrieval_metrics(query,g,ql,gl,split)
    prior=json.loads((P/'text-rotationquery-full-v1'/(split+'.json')).read_text())
    metric_error=max(abs(float(ap)-prior['mAP']),abs(float(precision)-prior['precision']))
    assert metric_error<1e-6,metric_error
    encoder.verify()
    if split=='sketchy_1':torch.save({k:v.cpu() for k,v in constants.items()},O/'constants.pt')
    result=dict(split=split,mAP=float(ap),precision=float(precision),map_k=k,p_k=p,
        queries=len(q),gallery=len(g),query_max_error=error,metric_max_error=metric_error,
        coverage=coverage,protocol=protocol(),source_bundle_sha256=pin,checkpoint=EXPECTED,
        full_benchmark=True,gallery_input_to_method=False,labels_input_to_method=False,
        query_order_independent=True,query_batch_independent=True,gradient=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':run(sys.argv[1])
