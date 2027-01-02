"""Recover logits on unobserved words from a 64-byte observation of an independent photo."""
import torch as t
import numpy as np

K=16


def store(p):
    u,ix=p.topk(K+1,dim=1)
    assert not (u[:,K-1]==u[:,K]).any()
    return ix[:,:K].to(t.int16).contiguous(),u[:,:K].half().contiguous()


def read(code):
    ix=code[0].long()&65535
    v=code[1].double()
    assert ix.shape==v.shape and v.shape[1]==K and float(v.min())>0
    return ix,v


def cap(law,c,r):
    # Active set size j is the number of leading entries violating the ceiling
    # when the previous j entries have been saturated. Accurate reverse sums.
    ordered=law.sort(dim=1,descending=True).values
    rest=ordered.flip(1).cumsum(1).flip(1)
    rank=t.arange(len(law[0]),device=law.device,dtype=law.dtype)
    high=ordered*(r-c*rank)>rest*c
    assert not (high[:,1:]&~high[:,:-1]).any()
    j=high.sum(1,keepdim=True)
    multiplier=(r-j*c)/rest.gather(1,j)
    z=t.minimum(multiplier*law,c)
    gap=(z.sum(1,keepdim=True)-r).abs()
    assert float(gap.max())<1e-9
    return z,j,gap


def reconstruct(code,T,diagonal=False):
    ix,p=read(code)
    n,d=T.shape
    head=T[ix]
    m=(T.sum(0)-head.sum(1))/(n-K)
    A=head-m[:,None]
    G=A@A.transpose(1,2)
    r=1-p.sum(1,keepdim=True)
    c=p[:,-1:]
    assert (r>0).all() and (c*(n-K)>r).all()
    target=(p*(n-K)/r).log()
    if diagonal:coef=target/G.diagonal(dim1=1,dim2=2)
    else:coef=t.linalg.solve(G,target[:,:,None]).squeeze(-1)
    est=(coef[:,None]@A).squeeze(1)
    err=((A@est[:,:,None]).squeeze(-1)-target).abs().amax(1,keepdim=True)
    if not diagonal:assert float(err.max())<1.e-8
    logits=(est@T.T).scatter_(1,ix,-t.inf)
    law=logits.softmax(1)
    tail,count,gap=cap(law,c,r)
    base=r/(n-K)
    z=tail-base
    z.scatter_(1,ix,0.)
    return z,t.cat([est.norm(dim=1,keepdim=True),count.double(),err,gap],1)


def jensen(p,B,T,ix):
    keep=p.gather(1,ix)
    A=T[ix]
    m=(T.sum(0)-A.sum(1))/(len(T)-K)
    v=B.double()*90
    a=((A-m[:,None])@v[:,:,None]).squeeze(-1)
    b=(keep*(len(T)-K)/(1-keep.sum(1,keepdim=True))).log()
    L=(v@T.T).scatter_(1,ix,-t.inf)
    J=L.logsumexp(1)-np.log(len(T)-K)-(m*v).sum(1)
    err=(a-b-J[:,None]).abs().amax(1)
    assert J.min()>-1.e-10 and err.max()<1.e-8
    return t.stack([J,b.mean(1),err],1)


def head(code,n):
    ix,p=read(code)
    dense=t.zeros(len(p),n,dtype=p.dtype,device=p.device)
    mean=(1-p.sum(1,keepdim=True))/(n-K)
    return dense.scatter_(1,ix,p),mean


def elements(p,T,unperm=None,check=False,B=None):
    code=store(p)
    n=len(T)
    h,avg=head(code,n)
    center=t.where(h==0,avg,h)
    base,stats=reconstruct(code,T)
    info={}
    result=dict(only=h,flat=center,test=base)
    if check:
        control,_=reconstruct(code,T[unperm])
        diag,_=reconstruct(code,T,True)
        ix,_=read(code)
        gt=(p-avg).scatter_(1,ix,0.)
        result.update(shuffle=control,diag=diag,true=gt)
        info=dict(error=stats,initial=jensen(p,B,T,ix),
                  l1=t.stack([(gt-v).abs().sum(1) for v in (0.,base,control,diag)],1))
    return result,info


def top(q):
    u,ix=q.topk(K+1,dim=1)
    assert not (u[:,K-1]==u[:,K]).any()
    return t.zeros_like(q).scatter_(1,ix[:,:K],u[:,:K])


def score(q,d):
    e=q@d['flat'].T
    return e+top(q)@d['test'].T
