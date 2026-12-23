"""Port the exact B1 geometry to a variable-size text vocabulary. No score fusion."""
from .radial import io,torch,np,metric,normalize
from . import native_ties as nt,paired_rivals as pv,refine_measure as rm
from torch.nn import functional as F
from types import SimpleNamespace


def model(T):
    x,y=T.double().cpu()
    assert x.shape==y.shape and x.size(1)==512
    def basis(a):
        return torch.linalg.svd(a,full_matrices=False)[1:]
    def exclude(a,q):
        return F.normalize(a-(a@q)@q.T,dim=1)
    def geometry(a,power):
        s,v=basis(a)
        spec=s.square()/len(a)
        return v.T.contiguous(),(spec+.1*spec.max()).pow(power)
    domain=basis(x-y)[1][:4].T.contiguous()
    x=exclude(x,domain)
    common=basis(x)[1][:1].T.contiguous()
    x=exclude(x,common)
    inp,alpha=geometry(x,-.125)
    atoms=F.normalize((x@inp)*alpha,dim=1)
    target=exclude(y,basis(y)[1][:2].T.contiguous())
    out,beta=geometry(target,-.5)
    fields=dict(domain=domain,common=common,input_basis=inp,input_scale=alpha,
                atoms=atoms,target=target,output_basis=out,output_scale=beta)
    return SimpleNamespace(**{k:v.cuda() for k,v in fields.items()})

def dense(m,X):
    out=[]
    for batch in X.split(128):
        q=normalize(batch.double(),dim=-1)
        for U in (m.domain,m.common):
            q=normalize(q-(q@U)@U.T,dim=-1)
        q=normalize((q@m.input_basis)*m.input_scale,dim=-1)
        text=(30*(q@m.atoms.T)).softmax(1)@m.target
        text=normalize(((text@m.output_basis)*m.output_scale)@m.output_basis.T,dim=-1)
        out.append(normalize(text,dim=-1).float())
    return torch.cat(out)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    assert io.sha(pv.__file__)==r['b1']
    X=c['q'].cuda();Y=c['g'].cuda()
    t=rm.bank(c)[0]
    def test(q):
        g=torch.tensor(r['g']);y=g[torch.tensor(r['s'])]
        rows=[]
        for l in range(0,len(q),64):
            sl=slice(l,l+64);v=(q[sl]@Y.T).cpu()
            z=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
            if l%4096==0:
                a=metric.metrics.evaluate_batch(list(zip(v,y[sl],strict=True)),g,0,100)
                torch.testing.assert_close(z,a,rtol=0,atol=1e-6)
            rows.append(z)
        x=torch.cat(rows).numpy()
        print(x.astype(float).mean(0),flush=True)
        return x
    m=model(c['W'])
    small=pv.query(m,X,601,30.)
    err=float((small-dense(m,X)).abs().max())
    print('dense check',err,flush=True);assert err<1e-6
    ref=test(small)
    np.testing.assert_allclose(ref,r['B'][:,:2],atol=1e-6,rtol=0)
    print('building expanded geometry',flush=True)
    m=model(t)
    top=test(pv.query(m,X,601,30.))
    full=test(dense(m,X))
    np.savez_compressed(io.OUT/'refine_baseline.npz',ref=io.sha(io.OUT/'native_support.npz'),b=ref,
        err=err,top=top,full=full,code=io.sha(__file__),pv=io.sha(pv.__file__),rm=io.sha(rm.__file__),
        ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
