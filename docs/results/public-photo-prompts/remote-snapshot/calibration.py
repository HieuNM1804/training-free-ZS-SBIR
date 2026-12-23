import torch,math
@torch.inference_mode()
def transport_bias(similarity, temperature, prior=None, iterations=500):
    n,c=similarity.shape
    prior=torch.full((c,),1/c,device=similarity.device,dtype=torch.float64) if prior is None else prior.double()
    logk=similarity.double()/temperature
    v=torch.zeros(c,device=similarity.device,dtype=torch.float64)
    for i in range(iterations):
        u=-torch.logsumexp(logk+v,1)
        vn=prior.log()+math.log(n)-torch.logsumexp(logk+u[:,None],0)
        delta=float((vn-v).abs().max());v=vn
        if delta<1e-9:break
    mass=(logk+v).softmax(1).mean(0)
    return (temperature*v).float(),{'iterations':i+1,'mass_max_error':float((mass-prior).abs().max())}
@torch.inference_mode()
def contrastive_table(scores,mode='margin'):
    if mode=='raw':return scores.T
    if mode=='soft':return (100*scores-torch.logsumexp(100*scores,1,keepdim=True)).T
    top=scores.topk(2,dim=1)
    rival=top.values[:,:1].expand_as(scores).clone()
    rival.scatter_(1,top.indices[:,:1],top.values[:,1:2])
    return (scores-rival).T
