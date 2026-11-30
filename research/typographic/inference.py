"""Prespecified factorial scores with matched visual and additive controls."""
import torch
from torch.nn.functional import normalize
from render import frame,combine,normalize_pixels

@torch.inference_mode()
def measure(m,x,ids,t,strips,wordz,blankz):
    views={};target=t[ids]
    for image in (x,x.flip([-1])):
        canvas=frame(image);visual=normalize(m.encode_image(normalize_pixels(canvas)),dim=-1)
        scores={'framed':100*(visual[:,None]*target).sum(-1)}
        for key in ('real','scrambled'):
            composed=normalize(m.encode_image(combine(canvas,strips[key][ids])),dim=-1).reshape(len(x),16,-1)
            word=wordz[key][ids]
            interaction=composed-visual[:,None]-word+blankz[:,None]
            scores['interaction' if key=='real' else 'scrambled']=-100*(interaction*target).sum(-1)
            if key=='real':
                null=normalize(visual[:,None]+word-blankz[:,None],dim=-1)
                scores['additive_null']=-100*((null-visual[:,None]-word+blankz[:,None])*target).sum(-1)
        for name,logits in scores.items():
            sparse=torch.zeros(len(x),len(t),device=x.device)
            sparse.scatter_(1,ids,logits.softmax(-1))
            views.setdefault(name,[]).append(sparse)
    return {k:torch.stack(v).mean(0) for k,v in views.items()}
