import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def construct(visual,bad,good):
    bm=bad[1:].mean(0,keepdim=True);gm=good[1:].mean(0,keepdim=True)
    bd=bad[1:]-bm;gd=good[1:]-gm
    pieces=dict(native=bm+bd,good_mean=gm+bd,good_deviation=bm+gd,
        good_patches=gm+gd,bad_mean_only=bm.expand_as(bd),good_mean_only=gm.expand_as(gd))
    errors=dict(bad_reconstruction=float((pieces['native']-bad[1:]).abs().max()),
        good_reconstruction=float((pieces['good_patches']-good[1:]).abs().max()),
        centered_mean=float(max(bd.mean(0).abs().max(),gd.mean(0).abs().max())))
    assert max(errors.values())<1e-5,errors
    outputs={}
    for name,patches in pieces.items():
        x=torch.cat([bad[:1],patches],0)
        x=visual.transformer.resblocks[-1](x)
        outputs[name]=normalize(visual.ln_post(x[0])@visual.proj,dim=-1)
    return outputs,errors
