"""Sham lexical memberships for the fixed-prior sensitivity experiment."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q,g=[(100*(c[k].cuda()@t.T)).softmax(1) for k,t in zip(('q','g'),T)]
    assert (len(q),len(g),len(mu))==(14179,17100,33121)
    seeds=[42,43];d=32520/601-1;groups=[];error=0.;res=0.
    for seed in seeds:
        perm=torch.from_numpy(np.random.default_rng(seed).permutation(len(mu))).cuda()
        ix=torch.where(perm<601)[0];assert len(ix)==601
        u=q[:,ix];v=g[:,ix]
        groups.append((u,v,1+d*u.double().sum(1,keepdim=True),1+d*v.double().sum(1),mu[perm]))
    labels=torch.from_numpy(r['g']).long();y=labels[r['s']];vals=[]
    for i in range(0,len(q),64):
        sl=slice(i,i+64);x=q[sl];S=(x@g.T).double();rows=[S]
        for u,v,a,b,w in groups:
            N=(S+d*(u[sl]@v.T).double())/a[sl];rows.extend([N,S/b,N/b])
            if i==0:
                zq=rm.embed(c['q'][sl].cuda(),T[0],w,False)
                zg=rm.embed(c['g'][:256].cuda(),T[1],w,False)
                res=max(res,float((N[:,:256]/b[:256]-zq@zg.T).abs().max()));assert res<1e-5
        h=torch.stack(rows).flatten(0,1).float().cpu();yy=y[sl].repeat(7)
        assert torch.isfinite(h).all() and h.min()>=0 and h.max()<=1.00001
        out=[]
        for k,pk in [(0,100),(200,200)]:
            m=metric.evaluate.batched_metrics(h,yy,labels,k,pk)
            j=(i//64%7)*len(x)
            ref=metric.metrics.evaluate_batch([(h[j],yy[j])],labels,k,pk)
            error=max(error,float((m[j]-ref[0]).abs().max()));assert error<1e-6
            out.append(m[:,0].reshape(7,len(x)))
        vals.append(torch.stack(out,2))
        if i%4096==0:print(i,flush=True)
    arr=torch.cat(vals,dim=1).double()
    sums=torch.stack([arr[:,y==j,:].sum(1) for j in range(25)],dim=1)
    print(arr.mean(1),error,res,flush=True)
    np.savez_compressed(io.OUT/'role_placebo.npz',sums=sums.numpy(),n=y.bincount().numpy(),err=error,res=res,seeds=seeds,
        code=io.sha(__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
