"""Intervene on the final CLS residual stream while holding its delivered patch message fixed."""

import torch
from torch.nn import functional as F


@torch.inference_mode()
def separate(reader,pixels):
    visual=reader.visual
    grid=visual.conv1(pixels).flatten(2).transpose(1,2)
    seq=visual.ln_pre(torch.cat((visual.class_embedding.expand(len(grid),1,-1),grid),1)
                      +visual.positional_embedding).transpose(0,1)
    for block in reader.blocks[:-1]:
        seq=block(seq)
    last=reader.blocks[-1]
    x=last.ln_1(seq).transpose(0,1)
    att=last.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    bq,bk,bv=att.in_proj_bias.chunk(3)
    q=F.linear(x[:,:1],wq,bq).reshape(len(x),12,1,64)
    keys=F.linear(x,wk,bk).reshape(len(x),50,12,64).transpose(1,2)
    weights=((q@keys.transpose(2,3))/8).softmax(-1)
    value=F.linear(x,wv).reshape(len(x),50,12,64).transpose(1,2)
    # The value bias is the same at every token and all attention probabilities sum to one.
    self_value=(weights[:,:,:,:1]@value[:,:,:1]).reshape(len(x),768)+bv
    carrier=seq[0]+F.linear(self_value,att.out_proj.weight,att.out_proj.bias)
    content=F.linear((weights[:,:,:,1:]@value[:,:,1:]).reshape(len(x),768),att.out_proj.weight)
    return carrier,content


def linear_post(visual,h):
    # Keep the learned LN gain and projection, removing the sample-dependent scale.
    return ((h-h.mean(1,keepdim=True))*visual.ln_post.weight)@visual.proj


def response(reader,base,message):
    visual=reader.visual
    layer=reader.blocks[-1]
    end=base+message
    before=base+layer.mlp(layer.ln_2(base))
    after=end+layer.mlp(layer.ln_2(end))
    f=visual.ln_post(after)@visual.proj
    f0=visual.ln_post(before)@visual.proj
    return {"full":F.normalize(f-f0,dim=1),"mlp":F.normalize(linear_post(visual,after-before),dim=1),
        "ln":F.normalize((visual.ln_post(end)-visual.ln_post(base))@visual.proj,dim=1),
        "feature":F.normalize(f,dim=1),"unit_difference":F.normalize(F.normalize(f,dim=1)-F.normalize(f0,dim=1),dim=1)}


@torch.inference_mode()
def image_readouts(reader,carrier,content,common):
    out={"linear":F.normalize(linear_post(reader.visual,content),dim=1)}
    for mode,base in (("own",carrier),("common",common.expand_as(carrier)),
                      ("norm_matched",F.normalize(common,dim=1)*carrier.norm(dim=1,keepdim=True)),
                      ("shuffled",common.roll(137,1).expand_as(carrier))):
        read=response(reader,base,content)
        out.update({mode+"/"+n:x for n,x in read.items()})
    return out
