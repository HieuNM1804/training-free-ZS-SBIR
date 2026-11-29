"""Shared frozen-model setup; no numerical entry point on the local machine."""
import sys,json,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'lexical-circuit-sbir-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit','visual-word-dictionary-diagnosis'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK,evaluate,summary
from dataset import Images
from render import rendered_bank
sys.path.insert(0,str(O))

def model():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu')
    m=build_model(ck.state_dict()).cuda().float().eval();m.requires_grad_(False)
    return m

def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def check_frozen(m,before):
    assert digest(m)==before and not torch.is_grad_enabled()
    assert all(not x.training for x in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())

def margin(z,bank,ids):
    logits=100*z@bank.T;correct=logits.gather(1,ids[:,None]).squeeze(1)
    logits.scatter_(1,ids[:,None],float('-inf'))
    return correct-logits.logsumexp(1)

def word_images():
    words=json.loads((P/'words.json').read_text())
    a,ma=rendered_bank(words);b,mb=rendered_bank(words,True)
    return a,b,dict(real=ma,permuted=mb)
