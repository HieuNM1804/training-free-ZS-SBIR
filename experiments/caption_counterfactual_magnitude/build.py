"""Reconstruct deletion magnitudes with the original public caption corpus."""
from pathlib import Path
import hashlib,json,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-counterfactual-magnitude-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')]
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest
from occurrences import records

@torch.inference_mode()
def main():
 start=time.time();torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 corpus=P/'caption-context-corpus';meta=json.loads((corpus/'corpus.json').read_text())
 assert hashlib.sha256((corpus/'captions.json').read_bytes()).hexdigest()==meta['captions_sha256']
 captions=json.loads((corpus/'captions.json').read_text());words=json.loads((B/'words.json').read_text())
 context=torch.load(P/'caption-context-v1/caption-bank.pt',weights_only=True)
 examples=records(captions,words,context['support']);assert len(examples)==66917
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
 encoder=CaptionEncoder(model);raw=torch.load(B/'raw-text-bank.pt',weights_only=True)
 canonical=encoder.encode(['a sketch of a '+w+'.' for w in words]);assert torch.equal(canonical,raw['source'])
 null=encoder.encode(['a sketch of a .'])
 original=torch.cat([canonical,context['features'][[x['caption'] for x in examples]]])
 removed=torch.cat([null.expand(601,-1),encoder.encode([x['erased'] for x in examples],256)])
 owners=torch.tensor(list(range(601))+[x['word'] for x in examples])
 # Preserve the exact parent rounding for its replay, and use true unit vectors
 # for the new cosine-difference identity and canonical shift control.
 parent_delta=original.double()-removed.double()
 delta=normalize(original.double(),dim=-1)-normalize(removed.double(),dim=-1)
 magnitude=delta.norm(dim=-1);assert bool((magnitude>1e-12).all())
 bank=dict(original=original,removed=removed,direction=normalize(parent_delta,dim=-1).float(),
   owners=owners,source=canonical,canonical_direction=normalize(parent_delta[:601],dim=-1).float(),magnitude=magnitude)
 assert digest(model)==expected
 torch.save(bank,O/'magnitude-bank.pt')
 report=dict(corpus_sha256=meta['captions_sha256'],parameter_sha256=expected,contexts=len(original),
   bank_sha256=hashlib.sha256((O/'magnitude-bank.pt').read_bytes()).hexdigest(),
   canonical_replay_exact=True,truncated=encoder.truncated,
   min_magnitude=float(magnitude.min()),max_magnitude=float(magnitude.max()),
   parent_direction_roundoff=float((normalize(delta,dim=-1)-bank['direction'].double()).abs().max()),seconds=time.time()-start)
 (O/'construction.json').write_text(json.dumps(report,indent=2));print('BUILD_COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
