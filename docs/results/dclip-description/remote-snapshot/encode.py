"""Create descriptor banks on Kaggle without gradients or model updates."""
from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'dclip-description-control'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from native_clip import build_model
from prompts import OfflineTokenizer
from phrases import groups,phrase

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(role):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();words=json.loads((P/'words.json').read_text())
    own,other,matched,perm=groups(words,O/'descriptors_imagenet.json')
    print('COVERAGE',json.dumps(dict(words=len(words),matched=len(matched),names=[words[i] for i in matched])),flush=True)
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);tokenizer=OfflineTokenizer(P);banks={};checks={}
    for name,descriptions in [('own',own),('permuted',other)]:
        texts=[];offset=[0]
        for word,ds in zip(words,descriptions):
            texts.extend(phrase(role,word,d) for d in (ds or ['']));offset.append(len(texts))
        tokens=tokenizer(texts);encoded=[]
        for batch in tokens.split(256):encoded.append(normalize(model.encode_text(batch.cuda()).float(),dim=1))
        features=torch.cat(encoded);bank=torch.stack([features[a:b].mean(0) for a,b in zip(offset,offset[1:])])
        # Check the actual mean-of-cosines implementation against vector averaging.
        probes=normalize(torch.randn(7,512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(42)),dim=1)
        direct=torch.stack([(probes@features[a:b].T).mean(1) for a,b in zip(offset,offset[1:])],1)
        err=float((direct-probes@bank.T).abs().max());assert err<2e-6
        banks[name]=bank.cpu();checks[name]=dict(prompts=len(texts),mean_cosine_error=err,norm_min=float(bank.norm(dim=1).min()),norm_max=float(bank.norm(dim=1).max()))
    native=torch.load(P/(role+'.pt'),weights_only=True)
    missing=[i for i in range(len(words)) if i not in matched]
    err=float((banks['own'][missing]-native[missing]).abs().max());assert err<2e-6,err
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    torch.save(dict(**banks,matched=torch.tensor(matched),permutation=torch.tensor(perm)),O/(role+'-bank.pt'))
    report=dict(role=role,matched=len(matched),total_words=len(words),matched_words=[words[i] for i in matched],
        checks=checks,unmatched_native_error=err,seconds=time.time()-start,parameters_before=before,parameters_after=after,
        gradients=False,training=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        corpus_sha256=hashlib.sha256((O/'descriptors_imagenet.json').read_bytes()).hexdigest(),
        bank_sha256=hashlib.sha256((O/(role+'-bank.pt')).read_bytes()).hexdigest())
    (O/(role+'-encode.json')).write_text(json.dumps(report,indent=2));print('ENCODE_DONE',role,flush=True)

if __name__=='__main__':main(sys.argv[1])
