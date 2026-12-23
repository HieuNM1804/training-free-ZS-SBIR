"""Projection of the native CLS-to-patch row onto a fixed-query order cone.
Inputs are internal states of one frozen ViT. No calibration examples or gradients.
"""
import torch
from torch.nn import functional as F

def ordered_projection(values, order_logits):
    """Exact unweighted decreasing isotonic regression over the last dimension.

    The interval formula uses O(L^2) memory per row and avoids CPU round trips.
    For equal order logits, sorting native values upwards forces the whole tie
    to pool. This realizes the equality constraint on the order level set.
    """
    if values.shape!=order_logits.shape or values.ndim<1:
        raise ValueError("One order logit per native attention weight is required")
    n=values.shape[-1]
    if n<1:raise ValueError("Empty attention row")
    secondary=values.argsort(dim=-1,stable=True)
    rank=order_logits.gather(-1,secondary).argsort(dim=-1,descending=True,stable=True)
    perm=secondary.gather(-1,rank)
    a=values.gather(-1,perm).double()
    pre=F.pad(a.cumsum(-1),(1,0))
    j=torch.arange(n,device=a.device)
    length=1+j[None,:]-j[:,None]
    avg=(pre[...,None,1:]-pre[...,:-1,None])/length.clamp_min(1)
    # x_i = min_{k<=i} max_{l>=i} average(a[k:l+1]).
    suffix=avg.flip(-1).cummax(-1).values.flip(-1)
    out=suffix.masked_fill(length<=0,torch.inf).amin(-2)
    return torch.empty_like(a).scatter_(-1,perm,out).to(values.dtype)

def projection_test(a,f,p):
    """Conservation, nonnegativity, primal feasibility and KKT row certificate."""
    order=f.argsort(dim=-1,descending=True,stable=True)
    v=p.double().gather(-1,order);u=a.double().gather(-1,order)
    t=f.gather(-1,order)
    lag=(v-u).cumsum(-1)
    drop=v[...,:-1]-v[...,1:]
    tie=t[...,:-1]==t[...,1:]
    # Dual prefix condition applies between distinct order blocks only.
    dual=lag[...,:-1].masked_fill(tie,0.)
    return torch.stack([lag[...,-1].abs().max(),(-v).clamp_min(0).max(),
                        (-drop).clamp_min(0).max(),drop.masked_fill(~tie,0).abs().max(),
                        (-dual).clamp_min(0).max(),(dual*drop).abs().max()])

def terms(last,seq,filters):
    """One native attention header and its patch order for each image and head."""
    x=last.ln_1(seq).transpose(0,1)
    att=last.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    bq,bk,bv=att.in_proj_bias.chunk(3)
    b,n,d=x.shape;h=att.num_heads;c=d//h
    q=F.linear(x[:,0],wq,bq).reshape(b,h,1,c)
    k=F.linear(x,wk,bk).reshape(b,n,h,c).transpose(1,2)
    v=F.linear(x,wv,bv).reshape(b,n,h,c).transpose(1,2)
    prob=((q@k.transpose(2,3)).squeeze(2)*(c**-.5)).softmax(-1)
    f=F.linear(x[:,1:],filters).transpose(1,2)
    return prob,v,f

def finish(visual,last,seq,weights,v):
    b=seq.size(1)
    read=(weights.unsqueeze(-2)@v).reshape(b,-1)
    h=seq[0]+last.attn.out_proj(read)
    return F.normalize(visual.ln_post(h+last.mlp(last.ln_2(h)))@visual.proj,dim=-1)

@torch.inference_mode()
def encode_last(visual,last,seq,filters):
    """Standalone intervention. CLS self-attention stays fixed."""
    prob,v,f=terms(last,seq,filters)
    p=ordered_projection(prob[...,1:],f)
    return finish(visual,last,seq,torch.cat([prob[...,:1],p],-1),v)
