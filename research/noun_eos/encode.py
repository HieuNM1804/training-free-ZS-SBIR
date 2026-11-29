"""Frozen public noun dictionary readout on Kaggle."""
import sys,json,hashlib,time
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'noun-eos-contribution-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','waffle-sbir-prior-art'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import CK
from prompts import OfflineTokenizer
sys.path.insert(0,str(O))
from readout import NounReadout

def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def encode_banks():
    assert Path('/kaggle/working').is_dir();start=time.time();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False);before=digest(m);op=NounReadout(m)
    tokenizer=OfflineTokenizer(P);words=json.loads((P/'words.json').read_text())
    banks={};checks={}
    for role,prefix in (('drawing','a drawing of a '),('photo','a photo of the ')):
        ids=tokenizer([prefix+w+'.' for w in words]);end=ids.argmax(1)
        first=int(tokenizer([prefix]).argmax(1)[0]);mask=torch.zeros_like(ids,dtype=torch.bool)
        period=int(tokenizer(['.'])[0,1]);boundary_count=0
        for j,w in enumerate(words):
            suffix=tokenizer([w+'.'])[0];send=int(suffix.argmax())
            assert torch.equal(ids[j,first:int(end[j])],suffix[1:send])
            stop=int(end[j])
            if int(ids[j,stop-1])==period:stop-=1
            else:
                assert w.endswith(')'),w
                boundary_count+=1
            mask[j,first:stop]=True
        features={k:[] for k in ('native','noun','all_source')}
        for off in range(0,len(ids),64):
            op.pos=end[off:off+64].cuda();op.mask=mask[off:off+64].cuda()
            native=normalize(m.encode_text(ids[off:off+64].cuda()),dim=-1)
            features['native'].append(native.cpu())
            for k,v in op.values.items():features[k].append(v.cpu())
        banks[role]={k:torch.cat(v) for k,v in features.items()}
        cache=torch.load(P/(role+'.pt'),weights_only=True).float()
        checks[role]=dict(cache_max_error=float((banks[role]['native']-cache).abs().max()),noun_spans_verified=True,merged_boundary_tokens=boundary_count)
    op.close();assert before==digest(m) and not torch.is_grad_enabled()
    assert all(not x.training for x in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks.update(parameter_sha256=before,attention_reconstruction_error=op.max_attention_error,additive_error=op.max_additive_error,seconds_encoding=time.time()-start)
    return banks,checks
