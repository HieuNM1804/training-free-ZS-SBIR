"""Independent-query TCA/EViT controls; frozen parameters, no cache or training."""
import math
import torch
from torch.nn.functional import normalize

def coreset(tokens,count=4):
    x=tokens.float();batch,n,width=x.shape
    selected=torch.zeros(batch,dtype=torch.long,device=x.device)
    ids=torch.arange(batch,device=x.device);distance=torch.full((batch,n),torch.inf,device=x.device)
    centers=[]
    for _ in range(min(count,n)):
        center=x[ids,selected];centers.append(center)
        distance=torch.minimum(distance,(x-center[:,None]).norm(dim=-1))
        selected=distance.argmax(-1)
    centers=torch.stack(centers,1)
    distances=torch.cdist(x,centers);assignment=distances.argmin(-1)
    result=[]
    for j in range(centers.shape[1]):
        d=distances[:,:,j];weight=torch.where(d>1e-8,1/d.clamp_min(1e-8),torch.ones_like(d))
        weight=weight*(assignment==j);weight=weight/weight.sum(-1,keepdim=True).clamp_min(1e-8)
        result.append((weight[:,:,None]*x).sum(1))
    return torch.stack(result,1).to(tokens.dtype)

def reduce_tokens(x,attention,rate,mode):
    patch=x[1:].permute(1,0,2);batch,n,width=patch.shape
    score=attention[:,:,0,1:].mean(1)
    selection=score.roll(17,-1) if mode=='permuted' else score
    keep=math.ceil((1-rate)*n);indices=selection.topk(keep,dim=-1).indices
    gather=lambda ix:patch.gather(1,ix[:,:,None].expand(-1,-1,width))
    mask=torch.ones(batch,n,device=x.device,dtype=torch.bool);mask.scatter_(1,indices,False)
    extra=(patch*score[:,:,None]*mask[:,:,None]).sum(1,keepdim=True)
    if mode=='evit':retained=gather(indices)
    else:
        direct=keep-2*(n+1-keep);assert direct>=1,(n,keep,direct)
        retained=torch.cat((gather(indices[:,:direct]),coreset(gather(indices[:,direct:]))),1)
    return torch.cat((x[:1],retained.permute(1,0,2),extra.permute(1,0,2)),0)

def encode(model,pixels,mode='native',rate=0.):
    v=model.visual;x=v.conv1(pixels)
    x=x.reshape(len(x),x.shape[1],-1).permute(0,2,1)
    cls=v.class_embedding.to(x.dtype)[None,None].expand(len(x),1,-1)
    x=v.ln_pre(torch.cat((cls,x),1)+v.positional_embedding.to(x.dtype)).permute(1,0,2)
    counts=[]
    for j,b in enumerate(v.transformer.resblocks):
        if mode=='native' or rate==0 or j not in (3,6,9):x=b(x)
        else:
            z=b.ln_1(x);message,att=b.attn(z,z,z,need_weights=True,average_attn_weights=False)
            x=reduce_tokens(x+message,att,rate,mode)
            x=x+b.mlp(b.ln_2(x))
        counts.append(x.shape[0])
    return normalize((v.ln_post(x[0])@v.proj).float(),dim=1),counts
