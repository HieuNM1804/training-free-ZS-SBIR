"""Encode the unchanged 601 public sketch prompts with frozen CLIP."""
from pathlib import Path
import hashlib,json,sys,torch
P=Path('/kaggle/working/clip-rank');O=P/'native-posterior-20k-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(P/'vocabulary-geometry-source'))
from text_encoder import FrozenTextEncoder

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    path=P/'vocabulary-geometry-source/words20k.json';expected='9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    words=json.loads(path.read_text());assert len(words)==len(set(words))==20000
    encoder=FrozenTextEncoder()
    source=encoder.encode(['a sketch of a '+w+'.' for w in words])
    assert source.shape==(20000,512) and not source.requires_grad
    previous=torch.load(P/'native-posterior-v1/source.pt',map_location='cuda',weights_only=True)
    assert torch.allclose(source[:601],previous,atol=1e-6,rtol=1e-6)
    encoder.verify();assert encoder.truncated==0
    torch.save(source.cpu(),O/'source.pt')
    record=dict(words_sha256=expected,source_sha256=hashlib.sha256((O/'source.pt').read_bytes()).hexdigest(),
        logit_scale=float(encoder.model.logit_scale.exp()),scale_source='frozen_checkpoint',words=20000,template='a sketch of a {word}.',training=False,gradients=False,wordnet=False)
    (O/'construction.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
if __name__=='__main__':main()
