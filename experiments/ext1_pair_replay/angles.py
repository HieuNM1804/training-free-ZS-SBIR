"""Exact all-pair squared distances on frozen embeddings. No class labels during inference."""
import numpy as np,torch
from experiments.ext1_visual_error_audit import trajectory as tr,capture as io
@torch.inference_mode()
def run():
    io.setup();Q,qs=tr.read('sketch','patch');G,gs=tr.read('photo','patch')
    _,gl,src=io.labels();y=gl[src];out=[]
    for k in range(18,23):
        q=Q[k].cuda().double();g=G[k].cuda().double();s=src.cuda();c=y.cuda();z=gl.cuda()
        def avg(X,L,m):
            n=L.bincount(minlength=m);t=X.new_zeros((m,512)).index_add_(0,L,X)
            return t,n[:,None]
        t,n=avg(q,s,len(gl));a,b=avg(q,c,25);u,v=avg(g,z,25)
        def dist(x):return (2-2*(x*q).sum(1))
        d=[dist((t[s]-q)/(n[s]-1).clamp_min(1)),dist((a[c]-t[s])/(b[c]-n[s])),
           dist((q.sum(0)-a[c])/(len(q)-b[c])),dist(g[s]),dist((u[c]-g[s])/(v[c]-1)),
           dist((g.sum(0)-u[c])/(len(g)-v[c])),(q-q.mean(0)).square().sum(1),
           (a[c]/b[c]-q.mean(0)).square().sum(1),dist(q)]
        out.append(torch.stack([torch.stack(d,1)[(c==j)&(n[s,0]>1)].mean(0) for j in range(25)]).cpu())
    res=torch.stack(out).numpy();assert abs(res[...,8]).max()<1e-6
    np.savez(io.OUT/'angles.npz',x=res,code=io.sha(__file__),sketch=qs['sha256'],photo=gs['sha256'])
if __name__=='__main__':run()
