"""Encode one fixed public caption corpus without benchmark access."""
from pathlib import Path
import hashlib,json,sys,time
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-context-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest
from lexical import support


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    corpus=P/'caption-context-corpus';meta=json.loads((corpus/'corpus.json').read_text())
    assert hashlib.sha256((corpus/'captions.json').read_bytes()).hexdigest()==meta['captions_sha256']
    captions=json.loads((corpus/'captions.json').read_text());assert len(captions)==100000
    words=json.loads((B/'words.json').read_text());assert len(words)==601
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    encoder=CaptionEncoder(model);raw=torch.load(B/'raw-text-bank.pt',weights_only=True)
    errors={}
    for key,role in [('source','sketch'),('target','photo')]:
        actual=encoder.encode(['a '+role+' of a '+word+'.' for word in words])
        errors[key]=float((actual-raw[key].cpu()).abs().max());assert errors[key]<1e-6
    features=encoder.encode(captions,256);lexical=support(captions,words)
    assert digest(model)==expected
    torch.save(dict(features=features,support=lexical,corpus_sha256=meta['captions_sha256']),O/'caption-bank.pt')
    report=dict(corpus=meta,parameter_sha256=expected,caption_count=len(captions),vocabulary=601,
        bank_reconstruction=errors,truncated=encoder.truncated,lexical_support_fraction=float(lexical.any(-1).float().mean()),
        caption_bank_sha256=hashlib.sha256((O/'caption-bank.pt').read_bytes()).hexdigest(),seconds=time.time()-start)
    (O/'construction.json').write_text(json.dumps(report,indent=2));print('BUILD_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':main()
