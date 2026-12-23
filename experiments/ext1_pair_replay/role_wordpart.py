"""Exact attribution of the sketch-selected top word and its collateral panel."""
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
    word=rm.embed(A[2],T[0],mu,True).argmax(1)
    own=panels[word];keys=t.arange(len(mu),device=word.device)
    sums=[];detail=[];err=0.
    for rank in range(2):
        key=(rank,1,1)
        Q=spec.swap(A,T[0],mu,*key);G=spec.swap(B,T[1],mu,*key)
        group=[]
        for fold in range(-1,10):
            rows=[]
            for l in range(0,len(y),64):
                sl=slice(l,l+64)
                if fold<8:keep=panels!=fold
                elif fold==8:keep=keys[None,:]!=word[sl,None]
                else:keep=(panels[None,:]!=own[sl,None])|(keys[None,:]==word[sl,None])
                v=((Q[sl]*keep)@G.T).cpu();assert v.min()>=0 and v.max()<=1.00001
                out=[]
                for mk,pk in [(0,100),(200,200)]:
                    a=metric.evaluate.batched_metrics(v,y[sl],g,mk,pk)
                    b=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],g,mk,pk)
                    err=max(err,float((a[-1]-b[0]).abs().max()));assert err<1e-6
                    out.append(a)
                rows.append(t.cat(out,1))
            h=t.cat(rows).double()
            group.append(h[:,[0,2]].float())
            if fold<8:sums.append(t.stack([h[y==k].sum(0) for k in range(25)]).numpy())
            print(key,fold,h.mean(0).tolist(),err,flush=True)
        full=t.stack(group,1)
        take=full[t.arange(len(y)),own.cpu()+1]
        detail.append(t.stack([full[:,0],full[:,9],full[:,10],take],1).numpy())
        del Q,G
    np.savez_compressed(io.OUT/'role_wordpart.npz',word=word.cpu().numpy(),ap=detail,ids=ids,spec=io.sha(spec.__file__),sums=sums,n=y.bincount().numpy(),err=err,ck=io.sha(ck),code=io.sha(__file__),ang=io.sha(ang.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
