"""Standalone label-free index. No fit stage and no dependence on other gallery items."""
from typing import NamedTuple
import torch as t


class Index(NamedTuple):
    image:t.Tensor
    log_z:t.Tensor
    ids:t.Tensor
    p:t.Tensor


def ids16(a):
    # Store words in signed int16, decode bits as unsigned below.
    return a.to(t.int16)


def decode(ids):
    return ids.int().bitwise_and(65535).long()


def nbytes(index):
    return sum(x.element_size()*x.numel() for x in index)


def probabilities(x,T):
    return ((90*x.to(T.dtype))@T.T).softmax(1)


def build(b,T,k=16,half=True):
    # T and query arithmetic in the deployment check are float32.
    image=b.half() if half else b.to(T.dtype)
    logits=(90*image.to(T.dtype))@T.T
    log_z=logits.logsumexp(1)
    val,ix=logits.topk(k,dim=1,sorted=True)
    p=(val-log_z[:,None]).exp()
    return Index(image,log_z,ids16(ix),p.half() if half else p)


def join(q,idx,T,random_ids=None,terms=False):
    # topk at each query is computed only once.
    n,d=q.shape
    k=idx.ids.shape[1]
    u,x=q.topk(k,dim=1,sorted=True)
    if random_ids is not None:
        x=random_ids.expand(n,-1)
        u=q.gather(1,x)
    y=decode(idx.ids)
    # First access: gather query responses at photo nominations.
    # Exclude query nominations already present in the second access.
    low=q.scatter(1,x,0.)
    w=low[:,y]
    values=idx.p.to(q.dtype)
    s=(w*values).sum(-1)
    z=t.zeros_like(q,dtype=t.bool).scatter_(1,x,True)[:,y]
    # Second access: reconstruct requested photo probabilities from that photo alone.
    text=T[x.flatten()]
    v=(90*idx.image.to(q.dtype))@text.T
    v=(v-idx.log_z[:,None]).exp().T.reshape(n,k,-1)
    score=s+(u[:,:,None]*v).sum(1)
    a=(1-u.sum(1,keepdim=True)-w.sum(-1)).clamp_min(0)
    b=(1-v.sum(1)-((~z)*values).sum(-1)).clamp_min(0)
    size=d-2*k+z.sum(-1)
    estimate=score+a*b/size
    if terms:
        phi=(q[:,y]*values).sum(-1)
        origin=(1-values.sum(1))/(d-k)
        cross=score+(a*origin)
        return dict(test=estimate,no_tail=score,ea=cross,photo=phi,
                    photo_mean=phi+(1-q[:,y].sum(-1))*origin,
                    sketch=(u[:,:,None]*v).sum(1),intersection=(q[:,y]*values*z).sum(-1))
    return estimate


def one(q,idx,T):
    return join(probabilities(q,T),idx,T)


def gather(q,idx,normalize=False):
    ids,p=idx
    v=p.to(q.dtype)
    x=(q[:,decode(ids)]*v).sum(-1)
    return x/v.sum(-1) if normalize else x
