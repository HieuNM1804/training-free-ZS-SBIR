"""Public text counterfactual construction; no benchmark data access."""
from pathlib import Path
import hashlib,json,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-counterfactual-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest
from occurrences import records

@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    corpus=P/'caption-context-corpus';meta=json.loads((corpus/'corpus.json').read_text())
    assert hashlib.sha256((corpus/'captions.json').read_bytes()).hexdigest()==meta['captions_sha256']
    captions=json.loads((corpus/'captions.json').read_text());words=json.loads((B/'words.json').read_text())
    context=torch.load(P/'caption-context-v1/caption-bank.pt',weights_only=True)
    examples=records(captions,words,context['support'])
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    encoder=CaptionEncoder(model);raw=torch.load(B/'raw-text-bank.pt',weights_only=True)
    canonical=encoder.encode(['a sketch of a '+w+'.' for w in words]);assert torch.equal(canonical,raw['source'])
    null=encoder.encode(['a sketch of a .'])
    original=torch.cat([canonical,context['features'][[x['caption'] for x in examples]]])
    removed=torch.cat([null.expand(601,-1),encoder.encode([x['erased'] for x in examples],256)])
    owners=torch.tensor(list(range(601))+[x['word'] for x in examples])
    delta=original.double()-removed.double();norm=delta.norm(dim=-1)
    valid=norm>1e-12;assert bool(valid[:601].all())
    assert digest(model)==expected
    torch.save(dict(original=original[valid],direction=normalize(delta[valid],dim=-1).float(),owners=owners[valid],canonical_direction=normalize(delta[:601],dim=-1).float(),source=canonical),O/'counterfactual-bank.pt')
    report=dict(public_corpus=meta,concepts=601,context_pairs=len(examples),excluded_zero_difference=int((~valid).sum()),parameter_sha256=expected,canonical_replay_exact=True,truncated=encoder.truncated,min_positive_difference_norm=float(norm[valid].min()),bank_sha256=hashlib.sha256((O/'counterfactual-bank.pt').read_bytes()).hexdigest(),seconds=time.time()-start)
    (O/'construction.json').write_text(json.dumps(report,indent=2));print('BUILD_COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
