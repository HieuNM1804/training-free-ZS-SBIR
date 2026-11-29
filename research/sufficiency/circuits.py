"""Fixed weight-derived circuit candidates, shared by both image domains."""
import torch
from torch.nn.functional import normalize

def circuit_indices(model,drawing,photo,count=32):
    visual=model.visual;block=visual.transformer.resblocks[9]
    messages=block.mlp.c_proj.weight.float().T
    maps=[]
    for later in list(visual.transformer.resblocks)[10:]:
        z=(messages-messages.mean(-1,keepdim=True))*later.ln_1.weight.float()
        width=z.shape[-1]
        maps.append(z@later.attn.in_proj_weight[2*width:].float().T@later.attn.out_proj.weight.float().T)
    z=sum(maps);z=(z-z.mean(-1,keepdim=True))*visual.ln_post.weight.float()
    decoded=normalize(z@visual.proj.float(),dim=-1)
    shared=normalize((drawing+photo)/2,dim=-1)
    shared=normalize(shared-shared.mean(0),dim=-1)
    return (shared@decoded.T).topk(count,dim=-1).indices

def constant_image(value,device='cuda'):
    mean=torch.tensor([.48145466,.4578275,.40821073],device=device)[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device=device)[None,:,None,None]
    return (torch.full((1,3,224,224),value,device=device)-mean)/std
