import torch,math
@torch.inference_mode()
def balanced_posterior(logits,iterations=100,prior=None):
    x=logits.double();n,c=x.shape;v=torch.zeros(c,device=x.device,dtype=x.dtype)
    for _ in range(iterations):
        u=-torch.logsumexp(x+v,1)
        new=(math.log(n/c) if prior is None else math.log(n)+prior.double().log())-torch.logsumexp(x+u[:,None],0)
        delta=float((new-v).abs().max());v=new
        if delta<1e-8:break
    p=(x+v).softmax(1).float()
    return p,float((p.mean(0)-(1/c if prior is None else prior)).abs().max())
@torch.inference_mode()
def neighbors(features,kmax=128):
    out=[]
    for lo in range(0,len(features),256):
        s=features[lo:lo+256]@features.T
        s[torch.arange(len(s),device=s.device),torch.arange(lo,lo+len(s),device=s.device)]=-torch.inf
        out.append(s.topk(min(kmax,len(features)-1),dim=1).indices)
    return torch.cat(out)
@torch.inference_mode()
def graph_decode(logits,indices,strength,balanced=True,steps=10,prior=None):
    p,_=balanced_posterior(logits,prior=prior) if balanced else (logits.softmax(1),0.)
    errors=[]
    for _ in range(steps):
        message=p[indices].mean(1)
        updated=logits+strength*message
        p,error=balanced_posterior(updated,prior=prior) if balanced else (updated.softmax(1),0.)
        errors.append(error)
    return p,errors
