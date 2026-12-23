"""Photo numerator attribution, diagnostics on the fixed Ext-1 gallery only."""
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score
import torch,numpy as np

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch');a=[]
    for i in range(0,len(v),64):
        sl=slice(i,i+64);t=v[sl].cuda();w=old['attention'][sl].cuda()
        a.append((freeze.linear(t.mean(2).flatten(1),op)/freeze.pool(t,w,op).norm(dim=1,keepdim=True)).double())
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    x=torch.cat(a);avg=x.new_zeros(len(ids),512);avg.index_add_(0,j,x/j.bincount()[j,None])
    h=torch.stack([avg[c==k].mean(0) for k in range(25)])
    u=((h.sum(0)-h[c]+(100*h[c]-avg)/99)/25)[j]
    q=old['visual'].cuda().double();y=gl[src];l=gl.cuda();rows=[]
    v,photo,op,p=freeze.cached('photo')
    z=torch.cat([freeze.pool(t.cuda(),w.cuda(),op) for t,w in zip(v.split(64),photo['attention'].split(64))])
    uniform=torch.cat([freeze.linear(t.cuda().mean(2).flatten(1),op) for t in v.split(64)]).double()
    g=photo['visual'].cuda().double();b=z.norm(dim=1).double().reciprocal()[None];z=z.double()
    err=float((z*b.T-g).abs().max());assert err<1e-6
    basis=torch.nn.functional.one_hot(l,25).double();basis/=basis.sum(0)
    def mean(x):return (x@basis)[:,l]
    db=b-mean(b)
    for i in range(0,len(q),64):
        sl=slice(i,i+64);s=q[sl]@g.T;a=-u[sl]@z.T;d=a*b;w=d-mean(d)
        a0=mean(a);out=[]
        def ap(t,k=2.):
            m=(t/k).float();assert m.abs().max()<1
            return score.evaluate.batched_metrics(m.cpu(),y[sl],gl,0,100)[:,0].double()
        n=db*(a+a0)/2;n-=mean(n)
        e=-u[sl]@uniform.T;part=(e-mean(e))*(b+mean(b))/2;part-=mean(part)
        sel=w-n-part
        for piece in (part,sel):
            out.extend([ap(s+piece),ap(s+n+piece)])
        assert (part+sel+n-w).abs().max()<1e-10
        rows.append(torch.stack(out,1))
        if i%4096==0:print(i,flush=True)
    out=torch.cat(rows).numpy();print(out.mean(0))
    np.savez_compressed(io.OUT/'photo_content.npz',x=out,cache=[log['sha256'],p['sha256']],code=io.sha(__file__),err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
