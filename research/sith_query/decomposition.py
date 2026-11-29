"""Frozen VO factors and public-concept decompositions for a SITH control."""
import torch
from torch.nn.functional import normalize
from sparse import comp

def prepare(model,dictionary,image_mean,layers=(8,9,10,11)):
    visual=model.visual
    centered=normalize(dictionary-dictionary.mean(0),dim=-1)
    prepared={};audit={}
    for index in layers:
        attn=visual.transformer.resblocks[index].attn
        width=attn.embed_dim;dim=width//attn.num_heads
        left=[];input_maps=[];identity_errors=[]
        for head in range(attn.num_heads):
            wv=attn.in_proj_weight[2*width+head*dim:2*width+(head+1)*dim].float()
            wo=attn.out_proj.weight[:,head*dim:(head+1)*dim].float()
            qo,ro=torch.linalg.qr(wo);qv,rv=torch.linalg.qr(wv.T)
            core,singular,vh=torch.linalg.svd(ro@rv.T,full_matrices=False)
            u=qo@core
            largest=u.abs().argmax(0);sign=u[largest,torch.arange(dim,device=u.device)].sign()
            u=u*sign[None]
            transform=u.T@wo
            identity_errors.append((u@transform-wo).abs().max().item())
            left.append(u);input_maps.append(transform)
        directions=torch.stack(left).transpose(1,2).reshape(-1,width)
        projected=normalize(visual.ln_post(directions)@visual.proj,dim=-1)
        projected=normalize(projected-image_mean,dim=-1)
        ids,weights,stats=comp(projected,centered,k=5,coherence=.3)
        prepared[index]={'u':torch.stack(left),'t':torch.stack(input_maps),
                         'ids':ids.reshape(attn.num_heads,dim,5),
                         'weights':weights.reshape(attn.num_heads,dim,5)}
        audit[index]=dict(stats,identity_error=max(identity_errors))
        assert max(identity_errors)<1e-5
    return prepared,audit

def gains(prepared,dictionary,task_ids):
    task=dictionary[task_ids]
    result={}
    for index,part in prepared.items():
        atoms=dictionary[part['ids']]
        similarity=torch.einsum('hske,bne->bhskn',atoms,task).amax(-1)
        result[index]=(similarity*part['weights'][None]).sum(-1).add(.3).clamp_min(.8)
    return result

def global_gains(prepared,dictionary):
    ids=torch.arange(len(dictionary),device=dictionary.device)[None]
    return gains(prepared,dictionary,ids)
