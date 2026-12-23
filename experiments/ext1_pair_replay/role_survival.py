"""Exact conditional winner in one image at either side of the final FFN."""
from pathlib import Path
from . import role_angular as ang
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm


def joint(a,b):
    # For sorted ratios a_i/b_i, max(a_j/a_i,b_j/b_i) switches at i.
    I=(a/b).argsort(-1);x=a.gather(1,I);y=b.gather(1,I)
    u=x.flip(1).cumsum(1).flip(1)/x
    w=torch.nn.functional.pad(y[:,:-1].cumsum(1),(1,0))/y
    return torch.empty_like(x).scatter_(1,I,1/(u+w))

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];_,paths=io.paths()
    x=c['q'].cuda();g=ang.extract(ck,paths,c['g'])[1:]
    assert len(x)==14179 and len(paths)==17100
    tags=['z','survive','pre','mid'];sums=[];errors=[];res=[]
    for key in tags:
        Q=rm.embed(x,T[0],mu,False)
        if key in ('z','pre'):
            G=rm.embed(g[int(key=='z')],T[1],mu,False)
        else:
            G=x.new_empty(len(paths),len(mu))
            for i in range(0,len(G),128):
                sl=slice(i,i+128);a,b=(100*(g[:,sl]@T[1].T)+mu.log()).double().softmax(-1)
                h=joint(a,b) if key=='survive' else (a*b).sqrt()
                if key=='survive':
                    assert (h<=torch.minimum(a,b)+1e-10).all()
                    res.extend(h.sum(1).tolist())
                G[sl]=(h/h.sum(1,keepdim=True))*(mu.min()/mu).sqrt()
        labels=torch.from_numpy(r['g']).long();y=labels[r['s']]
        out=[];err=0.
        for l in range(0,len(x),64):
            sl=slice(l,l+64);v=Q[sl]@G.T
            v=v.cpu();assert torch.isfinite(v).all()
            vals=[]
            for k,pk in ((0,100),(200,200)):
                a=metric.evaluate.batched_metrics(v,y[sl],labels,k,pk)
                ref=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],labels,k,pk)
                err=max(err,float((a[-1]-ref[0]).abs().max()));assert err<1e-6
                vals.append(a)
            out.append(torch.cat(vals,1))
        u=torch.cat(out).double()
        sums.append(torch.stack([u[y==j].sum(0) for j in range(25)]).numpy())
        print(key,u.mean(0).tolist(),err,flush=True);errors.append(err)
        del Q,G
    np.savez_compressed(io.OUT/'role_survival.npz',ang=io.sha(ang.__file__),res=res,tags=tags,sums=sums,n=y.bincount().numpy(),err=errors,
        code=io.sha(__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
