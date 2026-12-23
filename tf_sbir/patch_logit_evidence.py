"""An additive forward decomposition of the final frozen CLIP readout, including both normalizations."""

import torch
from torch.nn import functional as F


def normalized_parts(x0,x1,parts,center=False,eps=0.):
    # Symmetric product difference for x/r. Both terms use the same two endpoints,
    # so contributions sum exactly even when layer normalization changes the scale.
    if center:
        x0=x0-x0.mean(-1,keepdim=True);x1=x1-x1.mean(-1,keepdim=True)
        parts=parts-parts.mean(-1,keepdim=True)
    divisor=x0.shape[-1] if center else 1
    r0=(x0.square().sum(1,keepdim=True)/divisor+eps).sqrt().clamp_min(1e-20)
    r1=(x1.square().sum(1,keepdim=True)/divisor+eps).sqrt().clamp_min(1e-20)
    total=(x0+x1)[:,None,:]
    correction=(parts*total).sum(2,keepdim=True)/(divisor*r0*r1*(r0+r1))[:,None,:]
    return .5*((r0.reciprocal()+r1.reciprocal())[:,None,:]*parts-total*correction)


def layer_parts(layer,x0,x1,parts):
    return normalized_parts(x0,x1,parts,True,layer.eps)*layer.weight


def activation_slope(x0,x1):
    a,b=x0.double(),x1.double()
    diff=b-a
    sigmoid=lambda x:torch.sigmoid(1.702*x)
    mid=(a+b)/2
    p=sigmoid(mid)
    value=torch.where(diff.abs()>1e-8,(b*sigmoid(b)-a*sigmoid(a))/torch.where(diff==0,1.,diff),p+1.702*mid*p*(1-p))
    return value.to(x0)


@torch.inference_mode()
def decompose(reader,pixels):
    visual=reader.visual
    grid=visual.conv1(pixels).flatten(2).transpose(1,2)
    seq=visual.ln_pre(torch.cat((visual.class_embedding.expand(len(grid),1,-1),grid),1)
                      +visual.positional_embedding).transpose(0,1)
    for block in reader.blocks[:-1]:seq=block(seq)
    last=reader.blocks[-1];att=last.attn
    x=last.ln_1(seq).transpose(0,1)
    wq,wk,wv=att.in_proj_weight.chunk(3);bq,bk,bv=att.in_proj_bias.chunk(3)
    q=F.linear(x[:,:1],wq,bq).reshape(len(x),12,1,64)
    keys=F.linear(x,wk,bk).reshape(len(x),50,12,64).transpose(1,2)
    alphas=((q@keys.transpose(2,3))/8).softmax(-1)[:,:,0].transpose(1,2)
    vs=F.linear(x,wv).reshape(len(x),50,12,64)*alphas[:,:,:,None]
    c0=seq[0]+att.out_proj(vs[:,0].flatten(1)+bv)
    parts=F.linear(vs[:,1:].flatten(2),att.out_proj.weight)
    c1=c0+parts.sum(1)
    n0,n1=last.ln_2(c0),last.ln_2(c1)
    a0,a1=last.mlp.c_fc(n0),last.mlp.c_fc(n1)
    delta=F.linear(layer_parts(last.ln_2,c0,c1,parts),last.mlp.c_fc.weight)
    delta=F.linear(delta*activation_slope(a0,a1)[:,None,:],last.mlp.c_proj.weight)
    h0=c0+last.mlp.c_proj(last.mlp.gelu(a0))
    h1=c1+last.mlp.c_proj(last.mlp.gelu(a1))
    f0=visual.ln_post(h0)@visual.proj;f1=visual.ln_post(h1)@visual.proj
    df=layer_parts(visual.ln_post,h0,h1,parts+delta)@visual.proj
    du=normalized_parts(f0,f1,df)
    u0,u1=F.normalize(f0,dim=1),F.normalize(f1,dim=1)
    error=(u0+du.sum(1)-u1).abs().max()
    assert error<6e-5,float(error)
    return u0,u1,du,parts@visual.proj,error


def noun_evidence(u,contributions,raw,words):
    length=contributions.norm(dim=2)
    total=length.sum(1,keepdim=True).clamp_min(1e-20)
    mass=length/total
    unit=F.normalize(contributions,dim=2)
    mean=(mass[:,:,None]*unit).sum(1)
    output={}
    for name,z in (("exact",unit),("coordinate_control",unit.roll(137,2)),("value_control",F.normalize(raw,dim=2))):
        avg=(mass[:,:,None]*z).sum(1)
        # All three local readouts have the same barycenter, the single native CLIP embedding.
        local=u[:,None,:]+total[:,:,None]*(z-avg[:,None,:])
        assert ((mass[:,:,None]*local).sum(1)-u).abs().max()<5e-6
        logits=100*(local@words.T)
        p=(mass[:,:,None]*logits.softmax(2)).sum(1)
        marginal=torch.logsumexp(logits+mass.clamp_min(1e-30).log()[:,:,None],dim=1).softmax(1)
        output[name+"_mix"]=p
        output[name+"_marginal"]=marginal
    output["mass"]=mass;output["variation"]=total[:,0];output["net_fraction"]=mean.norm(dim=1)
    return output,unit
