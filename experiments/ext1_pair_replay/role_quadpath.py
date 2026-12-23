"""Ext-1 diagnostic only. Sample contradictory pairs by their contribution to the bound."""
from .role_biflip import io,torch,np,nt,rm,ranks,rp

def draw(z,y,g,rng):
    Y=y.cuda();G=g.cuda();Z=z.cuda();L=Z.new_zeros(Z.shape);A=Z.new_zeros(len(g),len(g))
    for k in range(25):
        P=(g==k).nonzero().flatten();N=(g!=k).nonzero().flatten();I=(y==k).nonzero().flatten()
        _,_,r=ranks(z[I],P,N);m=len(P);w=1./(m*(m+r-r.argsort(1).argsort(1)-1).float())
        L[I[:,None],P[None,:]]=w
        x=Z[I];a=x[:,P,None]
        for J in N.split(128):
            v=(w[:,:,None]*(a<x[:,None,J])).sum(0);A[P[:,None],J[None,:]]=v
    A=torch.minimum(A,A.T).tril(-1);H=A.flatten().cumsum(0,dtype=torch.double);total=H[-1].item()
    assert abs(total-394.462590178)<.0002,total
    idx=torch.searchsorted(H,torch.as_tensor(rng.random(131072)*total,device='cuda'),right=True)
    p=idx//len(g);n=idx%len(g);assert (A[p,n]>0).all();del A,H
    def sample(a,b):
        wrong=torch.empty_like(a);ctrl=torch.empty_like(a);error=[]
        for k in range(25):
            h=(G[a]==k).nonzero().flatten();u=(Y==k).nonzero().flatten()
            i=a[h,None];j=b[h,None];t=L[u,i]*(Z[u,i]<Z[u,j]);c=t.cumsum(1,dtype=torch.double)
            assert (c[:,-1]>0).all();r=torch.as_tensor(rng.random(len(h)),device='cuda')*c[:,-1]
            wrong[h]=u[torch.searchsorted(c,r[:,None],right=True).flatten()];ctrl[h]=u[torch.as_tensor(rng.integers(len(u),size=len(h)),device='cuda')]
        assert (Z[wrong,a]<Z[wrong,b]).all();return wrong,ctrl
    q,r=sample(p,n);v,w=sample(n,p)
    return p,n,torch.stack([q,r]),torch.stack([v,w]),total
@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q=c['q'].cuda();g=c['g'].cuda()
    Q=rm.embed(q,T[0],mu,False);G=rm.embed(g,T[1],mu,False)
    K=torch.cat([u@G.T for u in Q.split(64)]);del Q,G
    assert K.min()>0
    labels=torch.from_numpy(r['g']).long();y=labels[torch.from_numpy(r['s']).long()]
    p,n,qs,vs,total=draw(((K+1)*.5).clamp(max=1).cpu(),y,labels,np.random.default_rng(42))
    print('sampled',total,flush=True)
    raw=(K.double()/mu.min()).log();del K
    lmu=mu.double().log();T=T.double();er=[];results=[]
    for a,b in zip(qs,vs):
        part=[]
        for sl in torch.arange(len(p),device='cuda').split(128):
            i,j,k,l=a[sl],b[sl],p[sl],n[sl]
            x,y1,r1,t=q[i].double(),q[j].double(),g[k].double(),g[l].double()
            dp=lambda u,v:(u*v).sum(1)
            cls=dp(x-y1,r1-t)
            X=100*(x@T[0].T);Y=100*(y1@T[0].T);U=100*(r1@T[1].T);V=100*(t@T[1].T)
            pa=lambda u:(u+lmu).softmax(1)
            dx=X-Y;du=U-V
            cov=dp(dx*mu,du)-(dx@mu.double())*(du@mu.double())/mu.double().sum()
            s=dp(pa(X)-pa(Y),du);f=dp(dx,pa(U)-pa(V))
            F=lambda u:(u+lmu).logsumexp(1)
            zz=F(X+U)-F(X+V)-F(Y+U)+F(Y+V)
            orig=raw[i,k]-raw[i,l]-raw[j,k]+raw[j,l]
            er.append((zz-orig).abs().max())
            part.append(torch.stack([cls,cov,s,f,zz,orig],1))
        results.append(torch.cat(part));print('step',len(results),flush=True)
    D=torch.stack(results);assert (D[0,:,-1]<0).all()
    pick=D.sign()*.5+.5;g1=labels.cuda()[p];g2=labels.cuda()[n];rows=[]
    for i in range(-1,25):
        mask=(g1!=i)&(g2!=i);H=pick[:,mask]
        rows.append(torch.cat([H.mean(1),((1-H)*H[:,:,[0]]).mean(1),((1-H[:,:,[0]])*H).mean(1)],1))
    np.savez_compressed(io.OUT/'role_quadpath.npz',a=torch.stack(rows).cpu().numpy(),er=max(er).item(),total=total,code=io.sha(__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
