"""Agreement of distinct posterior draws on a photo, excluding self and optionally the photo axis."""
from . import native_ties as nt, refine_measure as rm
from .radial import io,torch as t,np,normalize


def agreement(p,T,x):
    avg=p@T
    norm=T.square().sum(1)[None,:];ax=x@T.T
    den=(p*(1-p));s=p.square()
    def coef(n,h):
        return (h-(s*n).sum(1))/(den*n).sum(1)
    return t.stack([coef(norm,avg.square().sum(1)),coef(norm-ax.square(),(avg-x*(avg*x).sum(1,True)).square().sum(1))])

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c);x=c['g'].cuda()
    Z=rm.embed(x,T[1],mu,False);P=rm.embed(x,T[1],mu,True)
    assert len(P)==17100
    U=T[1].double();h=mu.double();U=U-(h/h.sum())@U
    rows=[];err=0.
    for j in range(0,len(x),128):
        X=normalize(x[j:j+128].double());p=P[j:j+128].double();p=p/p.sum(1,True)
        C=agreement(p,U,X);assert C.isfinite().all() and C.abs().max()<1+1.e-6
        if j==0:
            q,k=p[:12].topk(31);q=q/q.sum(1,True)
            for i in range(12):
                S=U[k[i]];z=X[i];a=q[i];W=a[:,None]*a;W.fill_diagonal_(0)
                check=agreement(a[None,:],S,z[None,:])
                for l,V in enumerate((S,S-(S@z)[:,None]*z)):
                    G=V@V.T;oracle=(W*G).sum()/(W*G.diag()).sum()
                    err=max(err,float(abs(oracle-check[l,0])))
        rows.append(t.vstack([p.argmax(1),p.amax(1),p[:,:601].sum(1),p.square().sum(1),C]).cpu())
    assert err<1e-9
    np.savez_compressed(io.OUT/'role_coherence.npz',a=t.cat(rows,1).numpy(),length=Z.norm(dim=1).cpu().numpy(),err=err,code=io.sha(__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
