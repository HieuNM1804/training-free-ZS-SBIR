"""Drop blank visual tokens without changing pixels, positions, or weights."""
import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def occupied(pixels):
    mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
    std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
    raw=pixels*std+mean
    patches=raw.unfold(2,32,32).unfold(3,32,32)
    return patches.amin(dim=(1,4,5)).flatten(1)<(254.5/255.)

@torch.inference_mode()
def encode_pruned(model,pixels,mode='blank'):
    assert mode in ['native','blank','matched_random']
    visual=model.visual
    x=visual.conv1(pixels).flatten(2).permute(0,2,1)
    cls=visual.class_embedding.to(x.dtype)+torch.zeros((len(x),1,x.shape[-1]),device=x.device,dtype=x.dtype)
    x=visual.ln_pre(torch.cat([cls,x],1)+visual.positional_embedding.to(x.dtype))
    keep=occupied(pixels)
    if mode=='native':keep=torch.ones_like(keep)
    count=keep.sum(1)
    if mode=='matched_random':
        permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137)).to(x.device)
        keep=permutation.argsort()[None]<count[:,None]
    indices=(torch.arange(49,device=x.device)[None]+100*(~keep)).argsort(1)
    result=torch.empty((len(x),512),device=x.device,dtype=x.dtype)
    for n in count.unique().tolist():
        rows=torch.where(count==n)[0]
        selected=torch.cat([torch.zeros((len(rows),1),device=x.device,dtype=torch.long),indices[rows,:n]+1],1)
        tokens=x[rows[:,None],selected].permute(1,0,2)
        hidden=visual.transformer(tokens).permute(1,0,2)
        result[rows]=normalize((visual.ln_post(hidden[:,0])@visual.proj).float(),dim=1)
    return result,count
