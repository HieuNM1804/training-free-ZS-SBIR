"""Factor the order effect across roles at fixed final posterior spectra."""
from pathlib import Path
from itertools import product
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
    for key in product(range(2),repeat=2):
        Q=spec.swap(A,T[0],mu,key[0],1,1);G=spec.swap(B,T[1],mu,key[1],1,1);rows=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);v=(Q[sl]@G.T).cpu();assert v.min()>=0 and v.max()<=1.00001
            out=[]
            for mk,pk in [(0,100),(200,200)]:
                a=metric.evaluate.batched_metrics(v,y[sl],g,mk,pk)
                b=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],g,mk,pk)
                err=max(err,float((a[-1]-b[0]).abs().max()));assert err<1e-6
                out.append(a)
            rows.append(t.cat(out,1))
        h=t.cat(rows).double();del Q,G
        sums.append(t.stack([h[y==k].sum(0) for k in range(25)]).numpy())
        print(key,h.mean(0).tolist(),err,flush=True)
    np.savez_compressed(io.OUT/'role_orderdomains.npz',spec=io.sha(spec.__file__),sums=sums,n=y.bincount().numpy(),err=err,ck=io.sha(ck),code=io.sha(__file__),ang=io.sha(ang.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
