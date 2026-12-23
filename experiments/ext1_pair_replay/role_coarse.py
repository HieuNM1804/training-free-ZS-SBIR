"""Project z onto prior-weighted partitions of the text dictionary, never on gallery rows."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    x,g=c['q'].cuda(),c['g'].cuda();cand=[]
    for h in T:
        sim=h[:601].double()@h[601:].double().T
        right=sim.argmax(1);mutual=sim.argmax(0)[right]==torch.arange(601,device=h.device)
        cand.append(torch.where(mutual,right+601,-1));del sim
    E=torch.stack(cand);i=((E[0]>=0)&(E[0]==E[1])).nonzero().flatten();j=E[0,i]
    assert j.unique().numel()==len(i)>1
    perm=np.random.default_rng(42).permutation(len(j));k=j.clone();k[perm]=j[np.roll(perm,1)]
    assert (k!=j).all();print('pairs',len(i),flush=True)
    tags=['z','mutual','cycle'];sums=[];errors=[];res=[];records=[]
    for key in tags:
        def read(v,h):
            Z=rm.embed(v,h,mu,False)
            if key!='z':
                l=j if key=='mutual' else k
                assert l.shape==i.shape and l.unique().numel()==len(i) and (l>=601).all() and (l<33121).all()
                a,b=mu[i].sqrt(),mu[l].sqrt();den=(mu[i]+mu[l]).sqrt()
                pair=(Z[:,i]*a+Z[:,l]*b)/den
                err=(((pair.double()*den)-(Z[:,i].double()*a+Z[:,l].double()*b))).abs().max();res.append(float(err))
                Z[:,i]=pair;Z[:,l]=0
            return Z
        Q=read(x,T[0]);G=read(g,T[1])
        labels=torch.from_numpy(r['g']).long();y=labels[r['s']]
        out=[];err=0.
        for l in range(0,len(x),64):
            sl=slice(l,l+64);v=Q[sl]@G.T
            v=v.cpu();assert torch.isfinite(v).all()
            vals=[]
            for cut,pk in ((0,100),(200,200)):
                a=metric.evaluate.batched_metrics(v,y[sl],labels,cut,pk)
                ref=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],labels,cut,pk)
                err=max(err,float((a[-1]-ref[0]).abs().max()));assert err<1e-6
                vals.append(a)
            out.append(torch.cat(vals,1))
        u=torch.cat(out).double()
        records.append(u.numpy());sums.append(torch.stack([u[y==j].sum(0) for j in range(25)]).numpy())
        print(key,u.mean(0).tolist(),err,flush=True);errors.append(err)
        del Q,G
    np.savez_compressed(io.OUT/'role_coarse.npz',E=E.cpu(),order=k.cpu(),records=records,res=res,tags=tags,sums=sums,n=y.bincount().numpy(),err=errors,
        code=io.sha(__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
