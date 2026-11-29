"""Frozen visual tower with positional-grid interpolation, no parameter edits."""
import torch
from torch.nn.functional import normalize,interpolate

def encode(model,pixels):
    visual=model.visual;patches=visual.conv1(pixels)
    batch,width,h,w=patches.shape
    x=patches.reshape(batch,width,-1).permute(0,2,1)
    cls=visual.class_embedding.to(x.dtype)[None,None].expand(batch,1,-1)
    original=visual.positional_embedding.float()
    if h==7 and w==7:position=original
    else:
        grid=original[1:].reshape(7,7,width).permute(2,0,1)[None]
        grid=interpolate(grid,size=(h,w),mode='bicubic',align_corners=False)
        position=torch.cat((original[:1],grid[0].permute(1,2,0).reshape(-1,width)),0)
    x=visual.ln_pre(torch.cat((cls,x),1)+position.to(x.dtype))
    x=visual.transformer(x.permute(1,0,2)).permute(1,0,2)
    return normalize((visual.ln_post(x[:,0])@visual.proj).float(),dim=1)
