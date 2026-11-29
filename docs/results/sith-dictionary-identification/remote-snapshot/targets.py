"""Matched residual-space controls for the existing SITH decoder."""
import torch
from torch.nn.functional import normalize

def construct(model,photo,gallery,count=256):
    visual=model.visual;directions=[]
    for index in (8,9,10,11):
        attn=visual.transformer.resblocks[index].attn
        width=attn.embed_dim;dim=width//attn.num_heads
        for head in range(attn.num_heads):
            v=attn.in_proj_weight[2*width+head*dim:2*width+(head+1)*dim].float()
            o=attn.out_proj.weight[:,head*dim:(head+1)*dim].float()
            qo,ro=torch.linalg.qr(o);_,rv=torch.linalg.qr(v.T)
            left,_,_=torch.linalg.svd(ro@rv.T,full_matrices=False)
            u=qo@left
            maximum=u.abs().argmax(0)
            u*=u[maximum,torch.arange(dim,device=u.device)].sign()[None]
            directions.append(u.T)
    directions=torch.cat(directions)
    generator=torch.Generator(device='cuda').manual_seed(42)
    ids=torch.randperm(len(directions),device='cuda',generator=generator)[:count]
    chosen=directions[ids]
    random=normalize(torch.randn(chosen.shape,device='cuda',generator=generator),dim=-1)
    mean=gallery.mean(0)
    decode=lambda x:normalize(normalize(visual.ln_post(x)@visual.proj,dim=-1)-mean,dim=-1)
    dictionary=normalize(photo-photo.mean(0),dim=-1)
    gi=torch.randperm(len(gallery),device='cuda',generator=generator)[:count]
    return dictionary,{'dictionary_atoms':dictionary[:count],'gallery':normalize(gallery[gi]-mean,dim=-1),'singular':decode(chosen),'negative_singular':decode(-chosen),'random_residual':decode(random)},ids,gi
