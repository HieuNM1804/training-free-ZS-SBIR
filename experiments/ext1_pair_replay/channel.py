"""Ext-1 diagnostic. Signed square root of diagonal and normalized Gram structure separately."""
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze,bracket
from . import ref_bilinear as bl

def collect(b,t,score):
    i,j,l,r,w,gap=b
    lo,hi,mid=(t[i,k].double() for k in (l,r,j))
    v=mid-lo-(hi-lo)*w[:,None]
    order=.5+.25*((mid-lo).sign()+(mid-hi).sign())
    u,vv,q=(score[i,k].double() for k in (l,r,j))
    assert ((u<=q)&(q<=vv)).all() and (((q-u).sign()+(q-vv).sign())==0).all()
    defect=q*q-(1-w)*u*u-w*vv*vv
    assert torch.allclose(defect,-(q-u)*(vv-q),atol=2e-14,rtol=0)
    vals=torch.cat((torch.ones_like(w[:,None]),v,.5+.5*v.sign(),order,(u<0).double()[:,None]),1);out=[]
    for eps in [.001,.0001]:
        ok=gap<=eps
        out.append(t.new_zeros((len(t),14),dtype=torch.double).index_add_(0,i[ok],vals[ok]))
    return torch.stack(out,1)

@torch.inference_mode()
def run():
    io.setup();m,f,log=bl.messages('sketch');p=normalize(bl.signed_root(freeze.source('photo')[0]['visual'].cuda()))
    _,g,src=io.labels();y=g[src].cuda();g=g.cuda();src=src.cuda();picks=src.unique();stats=[];pairs=[];scores=[];err=0.
    for i in range(0,len(src),64):
        idx=torch.arange(i,min(i+64,len(src)),device='cuda');q=m[idx];a=bl.signed_root(q.transpose(1,2)@q)
        d=a.diagonal(dim1=1,dim2=2).sqrt();h=bl.signed_root(f[idx]);assert d.min()>0
        u=normalize(h);v=normalize(d*h.sign());t=h.abs()/d
        B=a*t[:,:,None]*t[:,None,:]
        def read(A):
            A=normalize(A.flatten(1)).view(-1,512,512)
            return torch.cat([((A@r.T)*r.T).sum(1) for r in p.split(1024)],1)
        s=u@p.T;z=torch.stack([s.square(),read(B),(v@p.T).square(),read(a)],2)
        err=max(err,(B.diagonal(dim1=1,dim2=2)-h.square()).abs().max().item());same=y[idx,None]==g
        def matched(sim):
            b=bracket(sim,same);keep=b[1]!=src[idx][b[0]]
            return collect(tuple(vv[keep] for vv in b),z,sim).cpu()
        stats.append(torch.stack([matched(s),matched(z[:,:,3].contiguous())],1));scores.append(z[:,picks])
    base=torch.cat(scores);assert err<1e-6
    for c in range(25):
        idx=(y==c).nonzero().flatten();ids=picks[g[picks]==c];assert len(ids)==100
        r=torch.searchsorted(ids,src[idx]);assert torch.equal(ids[r],src[idx]);n=r.bincount()[r].double()
        scores=base[idx][:,g[picks]==c].double();margin=scores[torch.arange(len(idx)),r][:,None]-scores[:,r]
        pair=margin+margin.transpose(0,1);w=(r[:,None]!=r)/(n[:,None]*n)
        assert abs(w.sum().item()-9900)<1e-6
        pairs.append((((1+pair.sign())*.5*w[:,:,None]).sum((0,1))/w.sum()).cpu())
    x=torch.cat(stats).numpy();a=torch.stack(pairs).numpy();print(a.mean(0),err)
    np.savez_compressed(io.OUT/'channel.npz',x=x,pair=a,err=err,cache=log['sha256'],code=io.sha(__file__),ref=io.sha(io.OUT/'spatial.npz'),bl=io.sha(bl.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
