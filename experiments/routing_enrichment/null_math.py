"""Exact first two moments of a common patch-position permutation."""
import itertools,torch

def moments(alpha,response):
    a=alpha.double();r=response.double();n=a.shape[-1]
    ac=a-a.mean(-1,keepdim=True);rc=r-r.mean(2,keepdim=True)
    enrichment=(ac[:,:,:,None]*rc).sum((1,2))
    aa=torch.einsum('bhn,bkn->bhk',ac,ac)
    rr=torch.einsum('bhnc,bknc->bhkc',rc,rc)
    variance=torch.einsum('bhk,bhkc->bc',aa,rr)/(n-1)
    independent=(ac.square().sum(-1)[:,:,None]*rc.square().sum(2)).sum(1)/(n-1)
    assert variance.min()>-1e-12 and independent.min()>-1e-12
    variance=variance.clamp_min(0);independent=independent.clamp_min(0)
    def standardized(v):
        zero=v==0
        z=enrichment/torch.where(zero,torch.ones_like(v),v.sqrt())
        return torch.where(zero,torch.zeros_like(z),z),zero
    z,zero=standardized(variance);iz,izero=standardized(independent)
    return dict(enrichment=enrichment,variance=variance,independent_variance=independent,
        standardized=z,independent_standardized=iz,zero=zero,independent_zero=izero)

def verify(alpha,response):
    a=alpha[:1,:,:6].double();a=a/a.sum(-1,keepdim=True);r=response[:1,:,:6,:8].double()
    analytic=moments(a,r)
    permutation=torch.tensor(list(itertools.permutations(range(6))),device=r.device)
    scores=torch.stack([(a[:,:,:,None]*r[:,:,ix]).sum((1,2)) for ix in permutation])[:,0]
    expected=(a[:,:,:,None]*r).sum((1,2))[0]-scores.mean(0)
    ac=a-a.mean(-1,keepdim=True);rc=r-r.mean(2,keepdim=True)
    matrix=torch.einsum('bhi,bhjc->bijc',ac,rc)
    direct=matrix.square().sum((1,2))/5
    errors=dict(enumerated_mean=float((expected-analytic['enrichment'][0]).abs().max()),
        enumerated_variance=float((scores.var(0,unbiased=False)-analytic['variance'][0]).abs().max()),
        direct_variance=float((direct-analytic['variance']).abs().max()))
    scaled=moments(a,3.7*r+.125)
    errors['scale_offset']=float((scaled['standardized']-analytic['standardized']).abs().max())
    assert max(errors.values())<1e-9,errors
    return errors
