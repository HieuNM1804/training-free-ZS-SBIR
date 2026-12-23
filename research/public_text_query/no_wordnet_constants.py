"""Rebuild every text-derived constant using only the original 601 concepts."""
from pathlib import Path
import hashlib,json,torch
from text_encoder import FrozenTextEncoder,EXPECTED
from frozen_text_query import FrozenTextQuery
P=Path('/kaggle/working/clip-rank');O=P/'rotation-no-wordnet-full-v1'
WORDS='040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3'

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    O.mkdir(exist_ok=True);assert not (O/'constants.pt').exists()
    words_path=P/'words.json'
    assert hashlib.sha256(words_path.read_bytes()).hexdigest()==WORDS
    words=json.loads(words_path.read_text());assert len(words)==len(set(words))==601
    encoder=FrozenTextEncoder()
    source=encoder.encode(['a sketch of a '+w+'.' for w in words])
    target=encoder.encode(['a photo of a '+w+'.' for w in words])
    base=FrozenTextQuery(source,target)
    left,values,right=torch.linalg.svd(base.source.T@base.target,full_matrices=False)
    constants=dict(domain=base.domain,common=base.common,input_basis=base.source_basis,
        input_scale=base.source_scale,atoms=base.source,target=base.target,
        output_basis=base.target_basis,output_scale=base.target_scale,
        rotation_left=left[:,:128],rotation_right=right[:128])
    assert all(torch.isfinite(t).all() and not t.requires_grad for t in constants.values())
    assert constants['atoms'].shape==constants['target'].shape==(601,512)
    encoder.verify();assert encoder.truncated==0
    torch.save({k:v.cpu() for k,v in constants.items()},O/'constants.pt')
    torch.save(dict(source=source.cpu(),target=target.cpu()),O/'raw-text-bank.pt')
    report=dict(vocabulary_size=601,vocabulary_sha256=WORDS,checkpoint=EXPECTED,
        constants_sha256=hashlib.sha256((O/'constants.pt').read_bytes()).hexdigest(),
        wordnet_used=False,all_geometry_recomputed_from_base_vocabulary=True,
        posterior_k=32,temperature=30,transport_rank=128,transport_weight=0.1,
        sketch_residual_weights=[0.0,0.1],domain_rank=4,source_common_rank=1,
        target_common_rank=2,source_power=0.25,source_floor=0.1,
        target_power=1.0,target_floor=0.1,training=False,gradient=False,
        gallery_used=False,benchmark_classes_used=False,hyperparameters_retuned=False)
    (O/'construction.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
