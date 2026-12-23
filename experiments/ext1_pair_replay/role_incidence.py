"""Paired prior intervention analysis at two depths on Ext-1. No new ranking rule."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q,g=[(100*(c[k].cuda()@t.T)).softmax(1) for k,t in zip(('q','g'),T)]
    assert (len(q),len(g),len(mu))==(14179,17100,33121)
    r1=32520/601-1
    a=1+r1*q[:,:601].double().sum(1,keepdim=True)
    b=1+r1*g[:,:601].double().sum(1)
    labels=torch.from_numpy(r['g']).long();y=labels[r['s']]
    vals=[];error=0.;errref=0.
    for i in range(0,len(q),64):
        sl=slice(i,i+64);x=q[sl];S=(x@g.T).double();A=(x[:,:601]@g[:,:601].T).double()
        N=(S+r1*A)/a[sl];v=torch.stack([S,N,S/b,N/b]).cpu()
        assert torch.isfinite(v).all() and 0<=v.min() and v.max()<=1.00001
        if i==0:
            zq=rm.embed(c['q'][sl].cuda(),T[0],mu,False)
            zg=rm.embed(c['g'][:256].cuda(),T[1],mu,False)
            error=float((N[:,:256]/b[:256]-zq@zg.T).abs().max());assert error<1e-5
        yy=y[sl].repeat(4);out=[]
        for t in (v.float(),v):
            u=t.flatten(0,1)
            for k,pk in [(0,100),(200,200)]:
                m=metric.evaluate.batched_metrics(u,yy,labels,k,pk)
                if u.dtype==torch.float32:
                    j=(i//64%4)*len(x)
                    ref=metric.metrics.evaluate_batch([(u[j],yy[j])],labels,k,pk)
                    errref=max(errref,float((m[j]-ref[0]).abs().max()));assert errref<1e-6
                out.append(m[:,0].reshape(4,len(x)))
        vals.append(torch.stack(out,2))
        if i%4096==0:print(i,flush=True)
    arr=torch.cat(vals,dim=1).double()
    sums=torch.stack([arr[:,y==j,:].sum(1) for j in range(25)],dim=1)
    print(arr.mean(1),error,errref,flush=True)
    np.savez_compressed(io.OUT/'role_incidence.npz',sums=sums.numpy(),n=y.bincount().numpy(),err=errref,res=error,
        code=io.sha(__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
