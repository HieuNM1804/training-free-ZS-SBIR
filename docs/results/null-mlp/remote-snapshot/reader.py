import torch

def transform(x,u,w):
    mean=x.mean(-1,keepdim=True);c=x-mean
    n=c.norm(dim=-1,keepdim=True);n2=n.square().clamp_min(1e-24)
    a=c@u;r=c-a[...,None]*u
    rn=r.norm(dim=-1,keepdim=True)
    z=w-((c@w)/n2.squeeze(-1))[...,None]*c
    zn=z.norm(dim=-1,keepdim=True)
    good=(n>1e-8)&(rn>1e-8)&(zn>1e-8)
    removed=r*n/rn.clamp_min(1e-24)
    sine=(a.abs()[...,None]/n.clamp_min(1e-24)).clamp(0,1)
    cosine=(1-sine.square()).clamp_min(0).sqrt()
    matched=cosine*c+sine*n*z/zn.clamp_min(1e-24)
    removed=torch.where(good,removed,c);matched=torch.where(good,matched,c)
    return removed+mean,matched+mean,dict(fallback=int((~good).sum()),mean_angle_cosine=float(cosine.mean()),mean_relative_change=float(((removed-c).norm(dim=-1,keepdim=True)/n.clamp_min(1e-24)).mean()))

@torch.inference_mode()
def reference(model):
    states=[]
    hook=model.visual.transformer.resblocks[10].ln_2.register_forward_pre_hook(lambda m,a:states.append(a[0].detach().clone()))
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    model.encode_image((torch.ones(1,3,224,224,device='cuda')-mean)/std);hook.remove()
    x=states[0][1:,0];c=x-x.mean(-1,keepdim=True)
    k=c.pow(4).mean(-1)/c.square().mean(-1).square()-3
    position=int(k.argmax());u=torch.nn.functional.normalize(c[position],dim=0)
    return u,u.roll(137),position

def fixture():
    rng=torch.Generator().manual_seed(137)
    x=torch.randn(29,768,generator=rng,dtype=torch.float64)
    u=torch.randn(768,generator=rng,dtype=torch.float64);u=u-u.mean();u=u/u.norm()
    a,b,meta=transform(x,u,u.roll(137));c=x-x.mean(-1,keepdim=True)
    ac=a-a.mean(-1,keepdim=True);bc=b-b.mean(-1,keepdim=True)
    errors=dict(mean=float((a.mean(-1)-x.mean(-1)).abs().max()),norm=float((ac.norm(dim=-1)-c.norm(dim=-1)).abs().max()),matched_norm=float((bc.norm(dim=-1)-c.norm(dim=-1)).abs().max()),distance=float(((a-x).norm(dim=-1)-(b-x).norm(dim=-1)).abs().max()),angle=float(((ac*c).sum(-1)-(bc*c).sum(-1)).abs().max()),removed_projection=float((ac@u).abs().max()))
    assert max(errors.values())<2e-10,errors
    zero=x-(c@u)[:,None]*u
    za,zb,_=transform(zero,u,u.roll(137))
    identity=max(float((za-zero).abs().max()),float((zb-zero).abs().max()))
    assert identity<2e-12,identity
    errors['zero_angle_identity']=identity
    return errors
