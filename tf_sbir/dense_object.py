"""Read a CLIP object vector from self-correlated tokens in a single unaltered view."""

import torch
from torch.nn import functional as F


@torch.inference_mode()
def inspect(reader, pixels, words):
    visual=reader.visual
    grid=visual.conv1(pixels).flatten(2).transpose(1,2)
    seq=visual.ln_pre(torch.cat((visual.class_embedding.expand(len(grid),1,-1),grid),1)
                      +visual.positional_embedding).transpose(0,1)
    for block in reader.blocks[:-1]:
        seq=block(seq)
    last=reader.blocks[-1]
    z=seq.transpose(0,1)
    att=last.attn
    q,k,v=(x.reshape(len(z),50,12,64).transpose(1,2) for x in
           F.linear(last.ln_1(z),att.in_proj_weight,att.in_proj_bias).chunk(3,dim=-1))
    qk=((q@k.transpose(2,3))/8).softmax(3)
    # The SCLIP reference implementation sums its two attention matrices. Doubling
    # ordinary attention isolates the effect of that gain from the change in correspondences.
    csa=((q@q.transpose(2,3))/8).softmax(3)+((k@k.transpose(2,3))/8).softmax(3)
    a=F.normalize(qk[:,:,0,1:].mean(1),p=1,dim=1)
    fields={}
    for name,weights in (("qk",qk),("gain",2*qk),("csa",csa)):
        read=att.out_proj((weights@v).transpose(1,2).reshape_as(z))
        h=z+read
        h=h+last.mlp(last.ln_2(h))
        all_tokens=F.normalize(visual.ln_post(h)@visual.proj,dim=2)
        patches=all_tokens[:,1:]
        fields[name+"_object"]=F.normalize((patches*a[:,:,None]).sum(1),dim=1)
        fields[name+"_cls"]=all_tokens[:,0]
        if name in ("qk","csa"):
            fields[name+"_uniform"]=F.normalize(patches.mean(1),dim=1)
            fields[name+"_mass"]=(a[:,:,None]*(100*(patches@words.T)).softmax(2)).sum(1)
        if name=="csa":
            # MaskCLIP-style attention-only control with the same correlative attention.
            content=F.normalize(visual.ln_post(read[:,1:])@visual.proj,dim=2)
            fields["attention_only"]=F.normalize((a[:,:,None]*content).sum(1),dim=1)
    return fields
