"""Precompute fixed context banks on Kaggle, retaining model parameters."""
from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'perception-context-sbir'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from native_clip import build_model
from prompts import OfflineTokenizer
from contexts import combinations,phrase

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(role):
    assert P.is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);tokenizer=OfflineTokenizer(P)
    words=json.loads((P/'words.json').read_text());groups=combinations();banks=[];generic=[];count=0
    for name,descriptions in groups:
        texts=[phrase(role,w,desc) for w in words+['object'] for desc in descriptions]
        tokens=tokenizer(texts).cuda();features=[]
        for b in tokens.split(256):features.append(normalize(model.encode_text(b).float(),dim=1))
        features=torch.cat(features).reshape(len(words)+1,len(descriptions),512)
        feature=normalize(features.mean(1),dim=1)
        banks.append(feature[:-1].cpu());generic.append(feature[-1].cpu());count+=len(texts)
        print(role,name,len(texts),round(time.time()-start,2),flush=True)
    tensor={'bank':torch.stack(banks,1),'generic':torch.stack(generic),'contexts':[n for n,_ in groups]}
    torch.save(tensor,O/(role+'-bank.pt'))
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    out=dict(role=role,contexts=len(groups),encoded_texts=count,seconds=time.time()-start,parameters_before=before,parameters_after=after,
        gradients=False,training=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        context_sha256=hashlib.sha256((O/'contexts.py').read_bytes()).hexdigest(),bank_sha256=hashlib.sha256((O/(role+'-bank.pt')).read_bytes()).hexdigest())
    (O/(role+'-encode.json')).write_text(json.dumps(out,indent=2));print('DONE',json.dumps(out),flush=True)

if __name__=='__main__':main(sys.argv[1])
