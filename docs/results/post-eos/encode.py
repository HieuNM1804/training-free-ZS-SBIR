"""Fixed repeated-EOS and native-padding readouts; Kaggle only."""
import sys,json,hashlib,time
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'post-eos-semantic-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','waffle-sbir-prior-art'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import CK
from prompts import OfflineTokenizer
sys.path.insert(0,str(O))

def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def encode_banks():
    assert Path('/kaggle/working').is_dir();start=time.time();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False);before=digest(m)
    tokenizer=OfflineTokenizer(P);words=json.loads((P/'words.json').read_text())
    banks={};checks={}
    for role,prefix in (('drawing','a drawing of a '),('photo','a photo of the ')):
        ids=tokenizer([prefix+w+'.' for w in words]);end=ids.argmax(1)
        assert int(end.max())+3<77;features={k:[] for k in ('native','repeated_eos','padding')}
        errors=[];causal=[]
        for off in range(0,len(ids),64):
            tokens=ids[off:off+64].cuda();pos=end[off:off+64].cuda();row=torch.arange(len(tokens),device='cuda')
            def states(z):
                x=m.token_embedding(z)+m.positional_embedding
                x=m.transformer(x.permute(1,0,2)).permute(1,0,2)
                return m.ln_final(x)@m.text_projection
            native=states(tokens);first=normalize(native[row,pos],dim=-1)
            expected=normalize(m.encode_text(tokens),dim=-1)
            errors.append(float((first-expected).abs().max()))
            changed=tokens.clone()
            for j in (1,2,3):changed[row,pos+j]=49407
            repeated=states(changed)
            causal.append(float((native[row,pos]-repeated[row,pos]).abs().max()))
            features['native'].append(first.cpu())
            features['padding'].append(normalize(native[row,pos+3],dim=-1).cpu())
            features['repeated_eos'].append(normalize(repeated[row,pos+3],dim=-1).cpu())
        banks[role]={k:torch.cat(v) for k,v in features.items()}
        cache=torch.load(P/(role+'.pt'),weights_only=True).float()
        checks[role]=dict(native_identity_error=max(errors),causal_prefix_error=max(causal),cache_max_error=float((banks[role]['native']-cache).abs().max()))
        assert max(errors)<1e-6 and max(causal)==0,checks[role]
    assert before==digest(m) and not torch.is_grad_enabled()
    assert all(not x.training for x in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks.update(parameter_sha256=before,seconds_encoding=time.time()-start)
    return banks,checks
