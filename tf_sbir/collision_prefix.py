"""An exact additive AP change at each prefix and in disjoint positive strata."""

import torch


GROUPS = ("head_supported", "head_outside", "tail_supported", "tail_outside")
COLUMNS = ("old_ap","new_ap","prefix","late","boundary","normalization","old_count","new_count",
           "prefix_gain","prefix_loss","head_precision_change","direct_change","old_perfect","new_perfect")


def order(x,k):
    scores = ((x.cpu()+1.)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.)
    return scores.topk(k,dim=1).indices


def audit(initial,updated,labels,targets,head,limit,bracket):
    n,m = initial.shape
    length = limit or m
    positive = labels[:,None]==targets[None]
    # Use the identical float64 baseline, stable sort and positive-score requirement as the probe.
    rank = initial.argsort(dim=1,descending=True,stable=True).argsort(dim=1)
    neg = initial.masked_fill(positive,torch.inf).sort(dim=1,stable=True).values
    low = torch.searchsorted(neg.contiguous(),initial.contiguous())
    ok = (low>0)&(low<(~positive).sum(1)[:,None])&(neg.gather(1,(low-1).clamp_min(0))>0)
    near = rank<head
    masks = torch.stack((near&ok,near&~ok,~near&ok,~near&~ok),2)&positive[:,:,None]
    counts = masks.sum(1).cpu()
    torch.testing.assert_close(counts[:,[0,2]].double(),bracket[:,1:,0].double().cpu())
    torch.testing.assert_close(counts[:,0:2].sum(1).double(),bracket[:,1,1].double().cpu())
    masks = masks.double().cpu()
    ranks = torch.arange(1,length+1,dtype=torch.double)
    def gather(v):
        idx = order(v.float(),length)
        h = masks.gather(1,idx[:,:,None].expand(-1,-1,4))
        curve = h.cumsum(1)
        a = curve.sum(-1)
        scale = 1/a[:,-1].clamp_min(1)
        raw = (h*(a/ranks)[:,:,None]).sum(1)
        return curve,a,scale,raw
    c0,n0,d0,v0 = gather(initial)
    c1,n1,d1,v1 = gather(updated)
    weight = .5*(d0+d1)
    # j/k contributes the increment of j(j+1)/2 when j increases by a hit.
    slope = .5*(n0+n1+1)
    summation = slope*weight[:,None]/(ranks*(ranks+1))
    summation[:,-1] = slope[:,-1]*weight/length
    delta = (c1-c0)*summation[:,:,None]
    early = delta[:,:min(head,length-1)].sum(1)
    late = delta[:,head:-1].sum(1)
    edge = delta[:,-1]
    norm = .5*(v0+v1)*(d1-d0)[:,None]
    old,new = v0*d0[:,None],v1*d1[:,None]
    effect = early+late+edge+norm
    torch.testing.assert_close(effect.sum(1),(new-old).sum(1),atol=1e-10,rtol=0)
    total = delta.sum(2)
    # With ties, the first head entries of topk(m) need not equal topk(head).
    def count_head(x):
        return positive.cpu().gather(1,order(x.float(),head)).double().sum(1)
    a,b = count_head(initial),count_head(updated)
    h = (b-a)/head
    scalars = torch.stack((old.sum(1),new.sum(1),early.sum(1),late.sum(1),edge.sum(1),norm.sum(1),
                           n0[:,-1],n1[:,-1],total.clamp_min(0).sum(1),total.clamp_max(0).sum(1),h,
                           (new-old).sum(1),a==head,b==head),1)
    by_group = torch.stack((old,new,early,late,edge,norm,counts.double()),2)
    return scalars,by_group
