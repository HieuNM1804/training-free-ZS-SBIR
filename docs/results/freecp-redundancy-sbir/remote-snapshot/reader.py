"""Partial FreeCP redundancy control, without LLMs or contour-dependent masks."""
import torch
from torch.nn.functional import linear,normalize

def minmax(x):
    return (x-x.amin(-1,keepdim=True))/(x.amax(-1,keepdim=True)-x.amin(-1,keepdim=True)).clamp_min(1e-8)

def read(model,pixels,text):
    v=model.visual;x=v.conv1(pixels)
    x=x.reshape(len(x),x.shape[1],-1).permute(0,2,1)
    x=torch.cat((v.class_embedding[None,None].expand(len(x),1,-1),x),1)
    x=v.ln_pre(x+v.positional_embedding).permute(1,0,2)
    affinities=[]
    for b in list(v.transformer.resblocks)[:-1]:
        z=b.ln_1(x);message,att=b.attn(z,z,z,need_weights=True,average_attn_weights=True)
        x=x+message;x=x+b.mlp(b.ln_2(x));affinities.append(att[:,1:,1:])
    b=v.transformer.resblocks[-1];z=b.ln_1(x);width=z.shape[-1]
    values=linear(z,b.attn.in_proj_weight[2*width:],b.attn.in_proj_bias[2*width:])
    dense=linear(values,b.attn.out_proj.weight,b.attn.out_proj.bias)
    dense=dense+b.mlp(b.ln_2(dense))
    dense=normalize(v.ln_post(dense.permute(1,0,2))@v.proj,dim=-1)[:,1:]
    native=b(x);native=normalize(v.ln_post(native[0])@v.proj,dim=-1)
    cam=(100*dense@text.T).softmax(-1).transpose(1,2)
    normalized=minmax(cam)
    affinity=torch.stack(affinities).mean(0)
    for _ in range(3):
        affinity=affinity/affinity.sum(1,keepdim=True).clamp_min(1e-8)
        affinity=affinity/affinity.sum(2,keepdim=True).clamp_min(1e-8)
    affinity=(affinity+affinity.transpose(1,2))/2
    affinity=affinity@affinity
    def consistency(matrix):
        refined=minmax(normalized@matrix.transpose(1,2))
        # Match released redundancy score denominator, not paper soft IoU.
        return (cam*refined).sum(-1)/(cam.sum(-1)+refined.sum(-1)).clamp_min(1e-8)
    return native,consistency(affinity),consistency(affinity.roll(13,1).roll(13,2))
