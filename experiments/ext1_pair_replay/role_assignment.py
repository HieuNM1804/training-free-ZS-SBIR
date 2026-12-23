"""Origin-independent two-source contrasts. Post-retrieval diagnostic only."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q,g=c['q'].cuda(),c['g'].cuda();Q=rm.embed(q,T[0],mu,False)
    G=rm.embed(g,T[1],mu,False)
    K=torch.cat([(u@G.T) for u in Q.split(64)]);del G,Q
    assert K.min()>0;K=(K/mu.min()).log()
    a=100*(g@T[1].T);a-=(a@mu)[:,None];C=(a+mu.log()).logsumexp(1).double()
    p=100*(q@T[0].T);p=(p+mu.log()).softmax(1)
    M=torch.cat([u@a.T for u in p.split(64)]);del p,a
    s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long);y=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)[s]
    w=torch.bincount(s)[s].double().reciprocal();V=torch.arange(len(y),device='cuda')
    H=torch.stack([M,K],2).double();J=H[:,:,1]-H[:,:,0]+C
    H=torch.cat([H,J[:,:,None]],2);own=H[V,s]
    out=H.new_zeros(625,10);err=[]
    for l in range(0,len(y),128):
        i=V[l:l+128,None];j=V[None,:];mask=(s[i]!=s[j])&(i<j)
        u,v=mask.nonzero(as_tuple=True);u=u+l
        left=own[u]-H[u,s[v]];right=own[v]-H[v,s[u]];D=left+right
        err.append((D[:,1]-D[:,0]-D[:,2]).abs().max())
        one=.5+.25*(left.sign()+right.sign());pair=.5+.5*D.sign()
        z=torch.cat([torch.ones_like(D[:,:1]),one,pair,D],1)*(w[u]*w[v])[:,None]
        out.index_add_(0,y[u]*25+y[v],z)
    err=max(t.item() for t in err);assert err<1e-9
    z=out.reshape(25,25,10);val=(z+z.transpose(0,1))/2
    np.savez_compressed(io.OUT/'role_assignment.npz',a=val.cpu().numpy(),err=err,code=io.sha(__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
