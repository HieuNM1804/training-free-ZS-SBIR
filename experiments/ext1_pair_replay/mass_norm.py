"""Per-photo control for the Ext-1 moment decomposition. No query or gallery statistics."""
from .mass import torch,np,io,freeze,normalize,conditional,score,signed_root,metric
from . import mass

@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('photo');op={k:t.double() for k,t in op.items()}
    def probe(V,A,f,verify=False):
        Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
        C=conditional(Z,A.mean(1));t=(C@f.double()[...,None]).squeeze(-1)
        den=(t*f.double()).sum(1);assert den.min()>0
        u=t/den.sqrt()[:,None];p=normalize(signed_root(f))
        baseline=(normalize(signed_root(u.float()))*p).sum(1).square()
        Q=normalize(signed_root(C.float()).flatten(1)).reshape(-1,512,512)
        full=((Q@p[...,None]).squeeze(-1)*p).sum(1)
        if verify:
            torch.testing.assert_close(full,score(C,p).diagonal(),atol=2e-6,rtol=0)
            torch.testing.assert_close(baseline,score(u[:,:,None]*u[:,None,:],p).diagonal(),atol=2e-6,rtol=0)
        B=u[:,:,None]*u[:,None,:]
        def terms(X,z):
            return torch.stack([((X@z[...,None]).squeeze(-1)*z).sum(1),X.flatten(1).norm(dim=1)],1)
        raw_b,raw_c=terms(B,f.double()),terms(C,f.double())
        torch.testing.assert_close(raw_b[:,0],raw_c[:,0],rtol=1e-10,atol=1e-12)
        root_b,root_c=terms(signed_root(B),p.double()),terms(signed_root(C),p.double())
        return torch.stack([raw_b,raw_c,root_b,root_c],1)
    rows=[]
    for l in range(0,len(v),64):
        sl=slice(l,l+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double();f=o['visual'][sl].cuda()
        h=probe(V,A,f,l==0)
        if l==0:torch.testing.assert_close(probe(V[:1],A[:1],f[:1]),h[:1],atol=2e-6,rtol=0)
        rows.append(h.cpu())
        if l%4096==0:print(l,flush=True)
    x=torch.cat(rows).numpy();assert x.shape==(17100,4,2) and np.isfinite(x).all()
    np.savez_compressed(io.OUT/'mass_norm.npz',x=x,code=io.sha(__file__),source=io.sha(mass.__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
