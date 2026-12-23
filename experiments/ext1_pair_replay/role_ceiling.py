"""Ext1 label-only post-evaluation analysis of the cost of immutable inversions."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def bounds(y,f):
    # y, f sorted by decreasing score. Each query has at least one positive.
    N=len(y);i,j=y.nonzero(as_tuple=True);m=y.sum(1)
    k=y.cumsum(1)[i,j];before=j+1-k;rank=k.double()
    def mean(t):return rank.new_zeros(N).index_add_(0,i,t)/m
    base=mean(rank/(j+1));result=[base]
    offsets=torch.arange(N,device=y.device)*y.size(1)
    for p in [False,True]:
        for n in [False,True]:
            allow=(f==n)&~y
            num=allow.cumsum(1)[i,j]*(f[i,j]==p)
            u=before-num
            u0=(u+offsets[i]).sort().values-offsets[i]
            upper=mean(rank/(rank+u0))
            block=~(allow|(y&(f==p)))
            blocked=allow.cumsum(1).masked_fill(~block,0).cummax(1).values[i,j]
            changes=(num-blocked).clamp_min(0)
            lower=mean(rank/(j+1-changes))
            result.extend([mean(num.double()/(j+1)),lower-base,upper-base])
    return torch.stack(result,1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    W=Q.argmax(1);g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    y=g[torch.as_tensor(r['s'],device='cuda',dtype=torch.long)];rows=[]
    for j in range(0,len(Q),64):
        a=slice(j,j+64);K=Q[a]@G.T;Y=y[a,None]==g[None,:]
        F=2*Q[a].gather(1,W[a,None])*G.T[W[a]]>K
        order=((1+K.cpu())*.5).topk(len(g),dim=1,sorted=True).indices.cuda()
        rows.append(bounds(Y.gather(1,order),F.gather(1,order)))
    x=torch.cat(rows);ref=np.load(io.META/'role_anova_ref.npz')['ap'][0]
    err=np.max(abs(ref-x[:,0].cpu().numpy()));assert err<1e-6
    v=x.new_zeros(25,13).index_add_(0,y,x);print(v.sum(0)*100/len(x))
    np.savez_compressed(io.OUT/'role_ceiling.npz',x=v.cpu().numpy(),n=y.bincount().cpu().numpy(),err=err,code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
