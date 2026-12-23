"""Attribute Gram and F errors to the union of two predicted words, holding AP ranks fixed."""
import numpy as np
from itertools import combinations

def pairs(c,g,s,q):
    N=np.zeros((25,601),int);np.add.at(N,(c,g),1)
    v=(N[c[s],q]==0)&(N.sum(0)[q]>0)
    return np.array([(i,j) for k in np.unique(s) for i,j in combinations(np.flatnonzero(v&(s==k)),2) if q[i]!=q[j]])

def attributable(cost,labels,gt,qt,ij):
    # Densities retain the full-query denominator. There is no change of ranking.
    L=cost.sum(-1,keepdims=True);assert np.min(L)>0
    out=np.zeros((len(ij),2,len(cost),25))
    for k,(i,j) in enumerate(ij):
        ids=np.flatnonzero((gt==qt[i])|(gt==qt[j]))
        for side,t in enumerate((i,j)):
            for h in range(len(cost)):
                out[k,side,h]=np.bincount(labels[ids],weights=cost[h,t,ids],minlength=25)/L[h,t]
    return out

def run():
    import torch
    from torch.nn.functional import normalize
    from .head_pairs import io,freeze
    from . import ref_bilinear as bl
    io.setup();q,f,log=bl.messages('sketch');g=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];p=normalize(bl.signed_root(g));ref=np.load(io.OUT/'gram_common.npz')['x'][[0,2]]
    z=np.load(io.OUT/'word_collision.npz');c,gt,s,qt=[z[k] for k in ('gl','gt','src','qt')]
    assert np.array_equal(c,gl.numpy()) and np.array_equal(s,src.numpy())
    ij=pairs(c,gt,s,qt);assert ij.shape==(2830,2)
    unique,ix=np.unique(ij.ravel(),return_inverse=True);idx=np.full(len(q),-1);idx[unique]=np.arange(len(unique))
    bank=np.empty((2,len(unique),len(g)),np.float64);err=0.
    for i in range(0,len(f),64):
        sl=slice(i,i+64);t=q[sl];a=normalize(bl.signed_root(t.mT@t).flatten(1)).view(-1,512,512)
        gram=torch.cat([((a@v.T)*v.T).sum(1) for v in p.split(1024)],1)
        for h,val in enumerate((f[sl]@g.T,gram)):
            score=val.cpu();order=((score+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(len(g),1).indices
            lab=gl[order];hit=(lab==y[sl,None]).double();w=hit/(hit.sum(1,True)*torch.arange(1,len(g)+1))
            cost=(1-hit)*w.flip(1).cumsum(1).flip(1)
            chk=cost.new_zeros(len(val),25).scatter_add_(1,lab,cost)
            err=max(err,float(np.abs(chk.numpy()-ref[h,sl]).max()))
            chosen=idx[sl]>=0
            if chosen.any():
                bank[h,idx[sl][chosen]]=torch.zeros_like(cost).scatter_(1,order,cost).numpy()[chosen]
    assert err<1e-7 and np.isfinite(bank).all()
    x=attributable(bank,c,gt,qt[unique],ix.reshape(-1,2))
    print('checked',err,ij.shape,x.shape,flush=True)
    np.savez_compressed(io.OUT/'rival_direct.npz',x=x,pairs=ij,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'gram_common.npz'),text=io.sha(io.OUT/'word_collision.npz'),gpu=torch.cuda.get_device_name())

if __name__=='__main__':
    import torch
    with torch.inference_mode():run()
