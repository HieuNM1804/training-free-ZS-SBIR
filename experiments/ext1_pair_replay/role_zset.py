"""One set-valued sketch descriptor versus the unmodified CLIP photo posterior."""
from pathlib import Path
import numpy as np
import torch as t


def contour(p,mass):
    """Probability of membership, rows are independent. No observations from the other role."""
    m=mass.double()/mass.double().sum()
    p=p.double()
    p=p/p.sum(1,keepdim=True)
    r=p/m
    v,order=r.sort(dim=1,descending=True,stable=True)
    mass_k=m[order].cumsum(1)
    steps=(v-t.nn.functional.pad(v[:,1:],(0,1)))*mass_k
    return t.empty_like(p).scatter_(1,order,steps.flip(1).cumsum(1).flip(1))


def temper(p,mass,reference):
    """Diagnostic only. Match the second moment of the normalized response."""
    m=mass.double()/mass.double().sum()
    def cost(h):
        return (h.square()@m)/(h@m).square()
    target=cost(reference)
    lo=t.zeros_like(target);hi=t.ones_like(target)
    r=(p.double()/m).log()
    r=r-r.amax(1,keepdim=True)
    assert (target>=1-1.e-9).all() and (cost(r.exp())>=target-1.e-7).all()
    for _ in range(30):
        a=(lo+hi)/2
        below=cost((a[:,None]*r).exp())<target
        lo=t.where(below,a,lo)
        hi=t.where(below,hi,a)
    h=(a[:,None]*r).exp()
    return h,a,(cost(h)/target-1).abs()


def transform(p,mass,mode):
    stats=[]
    out=t.empty_like(p)
    for j,x in enumerate(p.split(256)):
        if mode=='uniform':
            h=contour(x,t.ones_like(mass))
        else:
            h=contour(x,mass)
        assert h.min()>=0 and (h.amax(1)-1).abs().max()<1.e-9
        if mode=='power':
            h,alpha,err=temper(x,mass,h)
            stats.append(t.stack([alpha,err],1).cpu())
        out[j*256:j*256+len(x)]=h.float()
    return out,t.cat(stats).numpy() if stats else np.empty((0,2))


@t.inference_mode()
def run(path=__file__,ctrl=False):
    from .radial import io,metric
    from . import native_ties as nt,refine_measure as rm,role_energyclamp as ec
    io.setup();t.set_num_threads(2)
    r,c=nt.cached()
    T,mu=rm.bank(c)
    Q,G=[rm.embed(c[k].cuda(),T[i],mu,True) for i,k in enumerate(('q','g'))]
    assert Q.min()>0 and G.min()>0
    tags=['uniform','power'] if ctrl else ['sketch','photo']
    acc=[];errs=[];stats=np.empty((0,2))
    for mode in tags:
        if mode=='photo':
            b,_=transform(G,mu,mode)
            a=Q
        else:
            a,stats=transform(Q,mu,mode)
            b=G
        mat=t.cat([(x@b.T).cpu() for x in a.split(64)])
        assert mat.isfinite().all() and mat.min()>=0 and mat.max()<=1.00001
        out,e=ec.assess((j,mat[j:j+64]) for j in range(0,len(mat),64))
        print(mode,out.astype(float).mean(0),e,flush=True)
        acc.append(out);errs.append(e)
        del a,b,mat
    _,g,s=io.labels()
    y=g[s].numpy()
    sums=np.stack([[out[y==k].astype(float).sum(0) for k in range(25)] for out in acc])
    if ctrl:
        assert stats.shape==(14179,2) and stats[:,1].max()<1.e-6
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,tags=tags,
          ap=np.stack(acc)[:,:,[0,2]].astype('float32'),err=errs,
          alpha=np.quantile(stats[:,0],[0,.25,.5,.75,1]) if ctrl else [],
          mismatch=stats[:,1].max() if ctrl else 0.,g=g.numpy(),src=s.numpy(),
          nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),ec=io.sha(ec.__file__),
          ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__),
          seed=42,code=io.sha(path),body=io.sha(__file__),cache=r['cache'],
          ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
