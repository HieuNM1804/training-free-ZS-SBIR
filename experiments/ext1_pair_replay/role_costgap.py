"""Conditional penalty in source contrasts. Labels only after full retrieval."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    S=torch.cat([u@G.T for u in Q.split(64)]);assert S.min()>0
    s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long);g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    ids,rev,n=s.unique(return_inverse=True,return_counts=True);y=g[ids];assert len(ids)==2500
    p=mu.double();p=p/p.sum();b=(p/mu.min()).sqrt()
    G=G[ids].double()*b;G/=G.sum(1,keepdim=True);L=G/p;log=L.log()
    H=L.new_zeros(2500,2500,5);stats=[];errors=[]
    for l in range(0,len(Q),128):
        sl=slice(l,l+128);P=Q[sl].double()*b;P/=P.sum(1,keepdim=True);A=P>p
        K=P@L.T;low=P*(~A);w=low.sum(1,keepdim=True)
        v=low@L.T;t=v/K;u=(v/w).log()-(low/w)@log.T
        G=-torch.log1p(t*torch.expm1(-u))
        R=(P*A)@L.T+w*((low/w)@log.T).exp()
        z=torch.stack([w*u,t*u,G,K.log(),R.log()],2);assert z.isfinite().all()
        errors.append(torch.stack([(K.log()-R.log()-G).abs().max(),(t*u-G).min()]))
        H.index_add_(0,rev[sl],z/n[rev[sl],None,None])
    E=torch.stack(errors);assert E[:,0].max()<1e-9 and E[:,1].min()>-1e-9
    i,j=torch.triu_indices(len(ids),len(ids),1,device='cuda');out=H.new_zeros(625,6)
    for a,b in zip(i.split(131072),j.split(131072)):
        D=H[a,a]+H[b,b]-H[a,b]-H[b,a]
        out.index_add_(0,y[a]*25+y[b],torch.cat([torch.ones_like(D[:,:1]),D],1))
    u=out.reshape(25,25,6);u=(u+u.transpose(0,1))/2
    m=y[:,None]==y[None,:];gaps=H[:,:,2];own=gaps.diag()
    cost=gaps.new_zeros(25,3).index_add_(0,y,torch.stack([own,((gaps*m).sum(1)-own)/99,(gaps*(~m)).sum(1)/2400],1))/100
    np.savez_compressed(io.OUT/'role_costgap.npz',a=u.cpu().numpy(),err=E[:,0].max().item(),cost=cost.cpu().numpy(),code=io.sha(__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
