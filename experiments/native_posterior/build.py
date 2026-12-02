"""Encode the unchanged 601 public sketch prompts with frozen CLIP."""
from pathlib import Path
import hashlib,json,sys,torch
P=Path('/kaggle/working/clip-rank');O=P/'native-posterior-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(P/'vocabulary-geometry-source'))
from text_encoder import FrozenTextEncoder

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    path=B/'words.json';expected='040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    words=json.loads(path.read_text());assert len(words)==len(set(words))==601
    encoder=FrozenTextEncoder()
    source=encoder.encode(['a sketch of a '+w+'.' for w in words])
    assert source.shape==(601,512) and not source.requires_grad
    encoder.verify();assert encoder.truncated==0
    torch.save(source.cpu(),O/'source.pt')
    record=dict(words_sha256=expected,source_sha256=hashlib.sha256((O/'source.pt').read_bytes()).hexdigest(),
        logit_scale=float(encoder.model.logit_scale.exp()),scale_source='frozen_checkpoint',words=601,template='a sketch of a {word}.',training=False,gradients=False,wordnet=False)
    (O/'construction.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
if __name__=='__main__':main()
