"""Strict own-source wins by direct comparison of inverse ranks."""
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
    g=t.from_numpy(r['g']).long();y=g[r['s']];assert (len(y),len(g))==(14179,17100)
    sums=[];err=0.
    src=t.from_numpy(r['s']).long();has=src.bincount(minlength=len(g))>0
    assert (g[has].bincount()==100).all()
    for key in range(3):
        Q,G=(spec.swap(A,T[0],mu,key,1,1),rm.embed(B[2],T[1],mu,False)) if key<2 else (A[2],B[2])
        rows=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);v=(Q[sl]@G.T).cpu();m=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
            order=((v+1)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(len(g),1,sorted=True).indices
            hit=g[order]==y[sl,None];a=hit&has[order];b=hit&~has[order];own=order==src[sl,None]
            assert (a.sum(1)==100).all() and b.sum(1).min()>0
            prec=hit.cumsum(1).double()/t.arange(1,len(g)+1)
            def avg(z,mask):return (z*mask).sum(1)/mask.sum(1)
            positions=t.arange(len(g)).expand_as(order)
            rank=t.empty_like(order).scatter_(1,order,positions)
            later=rank>rank.gather(1,src[sl,None])
            same=g==y[sl,None];A1=same&has;B1=same&~has
            assert not later.gather(1,src[sl,None]).any()
            def count(mask):return (later&mask).sum(1).double()
            cross=avg((a&~own).cumsum(1),b)/99
            ap=avg(prec,hit);err=max(err,float((m[:,0]-ap).abs().max()));assert err<1e-6
            rows.append(t.stack([ap,avg(prec,a),avg(prec,b),count(A1)/99,count(B1)/b.sum(1),cross,count(same)/(hit.sum(1)-1)],1))
        h=t.cat(rows);del Q,G
        sums.append(h.numpy().astype('float32'));print(key,h.mean(0),err,flush=True)
    np.savez_compressed(io.OUT/'role_poolrank_strict.npz',spec=io.sha(spec.__file__),sums=sums,n=y.bincount().numpy(),err=err,ck=io.sha(ck),code=io.sha(__file__),ang=io.sha(ang.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
