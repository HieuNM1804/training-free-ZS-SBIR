"""Exact implicit diagonal 2-DPP semantic descriptor on the fixed vocabulary."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm,code_pair as cp

def mass(Z,mu):
    rows=[]
    for z in Z.split(256):
        p=z.double()*mu.double().sqrt()
        p=p/p.sum(1,keepdim=True)
        rows.append((p*(1-p)).sum(1))
    a=torch.cat(rows)
    assert a.min()>0 and a.max()<=1
    return a

def set_dot(Q,G,G2,aq,ag):
    shared=Q@G.T
    distinct=shared.square()-Q.square()@G2.T
    return 2*distinct/(aq[:,None]*ag[None,:])

def explicit(Q,aq):
    a,b=torch.triu_indices(Q.size(1),Q.size(1),1,device=Q.device)
    return 2*(Q[:,a]*Q[:,b])/aq[:,None]

def check():
    rng=torch.Generator().manual_seed(42)
    v=torch.randn(12,33,dtype=torch.double,generator=rng).softmax(1)
    mu=torch.arange(1,34,dtype=torch.double);mu=mu/mu.sum()
    z=v*(mu.min()/mu).sqrt();a=mass(z,mu)
    X=explicit(z,a)
    approx=set_dot(z,z,z.square(),a,a)
    torch.testing.assert_close(approx,X@X.T,atol=1e-13,rtol=0)
    full=(z[:,:,None]*z[:,None,:]).flatten(1)
    torch.testing.assert_close((full@full.T).sqrt(),z@z.T,atol=1e-13,rtol=0)
    perm=torch.randperm(33,generator=rng);u=z[:,perm]
    Y=explicit(u,mass(u,mu[perm]))
    torch.testing.assert_close(Y@Y.T,X@X.T,atol=1e-13,rtol=0)
    return float((approx-X@X.T).abs().max())

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);err=check()
    r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    aq=mass(Q,mu);ag=mass(G,mu)
    G=G.double();G2=G.square()
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    ids=s.unique();has=torch.bincount(s,minlength=len(g))>0
    assert torch.bincount(g[has]).eq(100).all()
    den=torch.arange(1,len(g)+1,device='cuda',dtype=torch.double)
    gl=g.cuda();rows=[];pairs=[];extrema=[1.,0.]
    for l in range(0,len(Q),128):
        sl=slice(l,l+128)
        # Compute one implicit dot over unordered pairs before using any labels.
        w=set_dot(Q[sl].double(),G,G2,aq[sl],ag)
        extrema=[min(extrema[0],float(w.min())),max(extrema[1],float(w.max()))]
        assert extrema[0]>0 and extrema[1]<=1.000001
        v=w.sqrt().float()
        lab=y[sl,None].cuda();u=nt.bounds(v,gl==lab)
        ok=gl[w.argsort(1,descending=True)]==lab
        exact=((ok.cumsum(1)/den)*ok).sum(1)/ok.sum(1)
        cpu=v.cpu()
        out=metric.evaluate.batched_metrics(cpu,y[sl],g,0,100)
        if l%2048==0:
            a=metric.metrics.evaluate_batch(list(zip(cpu,y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(out,a,rtol=0,atol=1e-6)
            print(l,extrema,flush=True)
        val=((cpu+1)*.5).clamp_max(1.)
        own=val.gather(1,s[sl,None]);mask=has[None,:]&(y[sl,None]==g)
        mask.scatter_(1,s[sl,None],False)
        win=((own>val)&mask).sum(1);tie=((own==val)&mask).sum(1)
        rows.append(torch.cat([out.double(),u.cpu(),torch.stack([win,tie],1).double(),exact[:,None].cpu()],1))
        pairs.append(w[:,ids].sqrt().cpu())
    pair=cp.summarize(torch.cat(pairs).cuda(),r,True)
    x=torch.cat(rows).numpy()
    print('AP P100 tie range source win/tie exact AP',x.mean(0),'pair',pair.mean(0),flush=True)
    np.savez_compressed(io.OUT/'distinct_pair.npz',x=x,pair=pair,err=err,bounds=extrema,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        cp=io.sha(cp.__file__),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
