"""Recomputed restricted vocabulary posteriors, Ext-1 only."""
from pathlib import Path
from .radial import io,torch as t,np,metric
from . import native_ties as nt,refine_measure as rm,role_angular as ang

from . import role_spectrum as spec

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths()
    A=ang.extract(ck,q,c['q']);B=ang.extract(ck,p,c['g'])
    rng=np.random.default_rng(42)
    ids=np.r_[rng.permutation(601)%8,rng.permutation(32520)%8]
    panels=t.from_numpy(ids).cuda()
    g=t.from_numpy(r['g']).long();y=g[r['s']];assert (len(y),len(g))==(14179,17100)
    sums=[];err=0.;res=0.
    for rank in range(2):
        key=(rank,1,1)
        for fold in range(-1,8):
            keep=panels!=fold
            def encode(x,h):
                assert T[h].shape==(len(keep),512)
                V=T[h][keep];prior=mu[keep]
                assert V.shape==(len(prior),512)
                if fold<0:return spec.swap(x,T[h],mu,*key)
                n=int(keep[:601].sum());out=rm.embed(x[2],V,prior,False)
                if rank:
                    nonlocal res
                    a=rm.embed(x[2,:32],T[h],mu,True)[:,keep].double()
                    a=a/a.sum(1,keepdim=True)*(mu.min()/prior.double()).sqrt()
                    res=max(res,float((a-out[:32]).abs().max()));assert res<1e-4
                else:
                    for l in range(0,len(out),256):
                        z=out[l:l+256];w=100*(x[1,l:l+256]@V.T)
                        for u in (slice(0,n),slice(n,None)):
                            i=w[:,u].argsort(dim=1,descending=True,stable=True)
                            v=z[:,u].sort(1,descending=True).values
                            z[:,u].scatter_(1,i,v)
                return out
            Q,G=encode(A,0),encode(B,1);rows=[]
            for l in range(0,len(y),64):
                sl=slice(l,l+64);v=((Q[sl])@G.T).cpu();assert v.min()>=0 and v.max()<=1.00001
                out=[]
                for mk,pk in [(0,100),(200,200)]:
                    a=metric.evaluate.batched_metrics(v,y[sl],g,mk,pk)
                    b=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],g,mk,pk)
                    err=max(err,float((a[-1]-b[0]).abs().max()));assert err<1e-6
                    out.append(a)
                rows.append(t.cat(out,1))
            h=t.cat(rows).double()
            sums.append(t.stack([h[y==k].sum(0) for k in range(25)]).numpy())
            print(key,fold,h.mean(0).tolist(),err,flush=True)
            del Q,G
    np.savez_compressed(io.OUT/'role_conditioned.npz',res=res,ids=ids,spec=io.sha(spec.__file__),sums=sums,n=y.bincount().numpy(),err=err,ck=io.sha(ck),code=io.sha(__file__),ang=io.sha(ang.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
