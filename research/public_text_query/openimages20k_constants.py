"""Construct the requested 20k, no-WordNet, no-final-residual query constants."""
from pathlib import Path
import hashlib,json,time,torch
from text_encoder import FrozenTextEncoder,EXPECTED
from frozen_text_geometry import FrozenTextGeometry
from frozen_rotation_query import FrozenRotationQuery
from openimages20k_vocabulary import build
P=Path('/kaggle/working/clip-rank');O=P/'rotation-openimages20k-full-v1'

def export(source,target):
    base=FrozenTextGeometry(source,target)
    left,_,right=torch.linalg.svd(base.source.T@base.target,full_matrices=False)
    return dict(domain=base.domain,common=base.common,input_basis=base.source_basis,
        input_scale=base.source_scale,atoms=base.source,target=base.target,
        output_basis=base.target_basis,output_scale=base.target_scale,
        rotation_left=left[:,:128],rotation_right=right[:128])

@torch.inference_mode()
def main():
    started=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    words,vocabulary=build(O);assert not (O/'constants.pt').exists()
    old=P/'rotation-no-wordnet-full-v1'
    bank=torch.load(old/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    reference=torch.load(old/'constants.pt',map_location='cuda',weights_only=True)
    rebuilt=export(bank['source'],bank['target'])
    error=float((FrozenRotationQuery(rebuilt,0.0)(bank['source'])-FrozenRotationQuery(reference,0.0)(bank['source'])).abs().max())
    assert error<1e-6;print('GEOMETRY_601_PARITY',error,flush=True)
    encoder=FrozenTextEncoder()
    source=encoder.encode(['a sketch of a '+w+'.' for w in words]);print('SOURCE_ENCODED',len(source),flush=True)
    target=encoder.encode(['a photo of a '+w+'.' for w in words]);print('TARGET_ENCODED',len(target),flush=True)
    for key,value in [('source',source),('target',target)]:
        assert torch.allclose(value[:601],bank[key],atol=1e-6,rtol=1e-6)
    constants=export(source,target)
    assert all(torch.isfinite(t).all() and not t.requires_grad for t in constants.values())
    encoder.verify();assert encoder.truncated==0
    torch.save({k:v.cpu() for k,v in constants.items()},O/'constants.pt')
    report=dict(vocabulary=vocabulary,checkpoint=EXPECTED,geometry_601_parity_error=error,
        constants_sha256=hashlib.sha256((O/'constants.pt').read_bytes()).hexdigest(),
        vocabulary_size=20000,wordnet_used=False,all_geometry_recomputed=True,
        posterior_k=32,temperature=30,transport_rank=128,transport_weight=0.1,
        sketch_residual_weight=0.0,hyperparameters_retuned=False,training=False,
        gradient=False,gallery_used=False,benchmark_classes_used=False,seconds=time.time()-started)
    (O/'construction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
