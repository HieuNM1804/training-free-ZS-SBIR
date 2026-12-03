import torch
from author_reference import lof_pytorch

def detectors(x,verify=False):
    published=[];canonical=[];scores=[];errors=[]
    for patch in x:
        dist=torch.norm(patch[:,None]-patch[None,:],dim=-1,p=2).square()
        knn,indices=dist.topk(31,largest=False);knn=knn[:,1:];indices=indices[:,1:]
        own=knn[:,-1,None]
        reach=torch.maximum(knn,own)
        density=30/torch.nan_to_num(reach.mean(-1),nan=1e-6)
        value=(density[indices]/density[:,None]).mean(-1)
        mask=value>torch.quantile(value.float(),.95)
        neighbor_distance=knn[:,-1][indices]
        standard_density=1/torch.maximum(knn,neighbor_distance).mean(-1)
        standard=(standard_density[indices]/standard_density[:,None]).mean(-1)
        standard_mask=standard>torch.quantile(standard.float(),.95)
        assert torch.isfinite(value).all() and torch.isfinite(standard).all()
        if verify:
            ix,ref=lof_pytorch(patch,n_neighbors=30,contamination=.05)
            assert torch.equal(mask.nonzero().flatten(),ix)
            error=float((ref-value).abs().max());assert error==0.;errors.append(error)
        published.append(mask);canonical.append(standard_mask);scores.append(torch.stack([value,standard]))
    return torch.stack(published),torch.stack(canonical),torch.stack(scores),max(errors,default=0.)

def repair(x,mask):
    coord=torch.cartesian_prod(torch.arange(7,device=x.device),torch.arange(7,device=x.device))
    offset=(coord[:,None]-coord[None]).abs().amax(-1)
    neighborhood=(offset==1)
    allowed=neighborhood[None]&~mask[:,None,:]
    denominator=allowed.sum(-1,keepdim=True)
    replacement=allowed.to(x.dtype)@x/denominator.clamp_min(1)
    changed=mask&(denominator.squeeze(-1)>0)
    return torch.where(changed[:,:,None],replacement,x),changed
