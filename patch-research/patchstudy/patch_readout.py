"""Single image reference for OpenAI CLIP ViT-B/32 in float32 eval mode."""
import torch
from torch.nn import functional as F

@torch.inference_mode()
def encode(visual, rgb, *, sketch, depth='mid', subtract=True):
    """Return one unit vector. Input is a standard resized uint8 HWC image."""
    if rgb.shape != (224,224,3) or rgb.dtype != torch.uint8:
        raise ValueError('Expected one RGB uint8 sketch or photo')
    if depth not in ('post','mid') or visual.training or visual.conv1.weight.dtype != torch.float32:
        raise ValueError('Use post or mid with CLIP.visual.float().eval()')
    x=rgb.to(visual.conv1.weight).permute(2,0,1).contiguous()/255
    mean=x.new_tensor([.48145466,.4578275,.40821073])[:,None,None]
    std=x.new_tensor([.26862954,.26130258,.27577711])[:,None,None]
    p=visual.conv1(((x-mean)/std)[None]).flatten(2).transpose(1,2)
    h=visual.ln_pre(torch.cat((visual.class_embedding[None,None],p),1)+visual.positional_embedding).transpose(0,1)
    blocks=visual.transformer.resblocks
    last=blocks[11]
    att=last.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    query=F.linear(last.ln_1(h[0,0]),wq,att.in_proj_bias[:768]).reshape(12,64)
    bank=torch.einsum('hc,hcw->hw',query,wk.reshape(12,64,768))/8
    for block in blocks[:10]:
        h=block(h)
    u=last.ln_1(blocks[10](h)[1:,0])
    if depth=='mid':
        u=(u+last.ln_1(h[1:,0]))*.5
    a=(bank@u.T).softmax(1)
    v=F.linear(u,wv).reshape(49,12,64)
    if sketch and subtract:
        i=torch.arange(49,device=x.device)
        rim=((i%7-3).abs()==3)|((i//7-3).abs()==3)
        a=a-rim.float()[None]/24
    z=F.linear(torch.einsum('hp,phd->hd',a,v).flatten(),att.out_proj.weight)
    return F.normalize(((z-z.mean())*visual.ln_post.weight)@visual.proj,dim=0)

@torch.inference_mode()
def retrieve_one(visual, rgb, photo_index, *, depth='mid'):
    """Index contains one precomputed mid-depth vector per photo, shape [N,512]."""
    return photo_index@encode(visual,rgb,sketch=True,depth=depth)
