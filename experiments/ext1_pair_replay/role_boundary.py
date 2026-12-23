"""Paired local probes around each positive. No modifications to any retrieval score."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def tangent(R,q):
    R=R.double(); q=q.double(); q=q/q.norm(dim=1,keepdim=True)
    h=R.mT@(R@q[:,None,:,None]); h=h.squeeze(-1)
    v=h-(h*q[:,None]).sum(-1,keepdim=True)*q[:,None]
    d=v/v.norm(dim=-1,keepdim=True)
    assert d.isfinite().all() and (d*q[:,None]).sum(2).abs().max()<1e-9
    return d

def brackets(probes,k,pos):
    b=probes[k];order=b.argsort(descending=True,stable=True)
    p=pos.gather(1,order);rank=torch.arange(p.size(1),device=b.device).expand_as(p)
    i,j=p.nonzero(as_tuple=True)
    left=torch.where(p,-1,rank).cummax(1).values[i,j]
    right=torch.where(p,p.size(1),rank).flip(1).cummin(1).values.flip(1)[i,j]
    have=(left>=0)&(right<p.size(1))
    a=order[i,left.clamp_min(0)];c=order[i,right.clamp_max(p.size(1)-1)];g=order[i,j]
    x=probes[:,i,g].double()-probes[:,i,a].double()
    y=probes[:,i,g].double()-probes[:,i,c].double()
    valid=have&(x[k]<0)&(y[k]>0)
    loss=1-p.cumsum(1)[i,j].double()/(j+1).double()
    # Positive vs linear interpolation. Cross multiply to avoid division.
    interp=x*y[k]-y*x[k]
    ans=torch.cat([.5+.5*x.sign(),.5-.5*y.sign(),.5*interp.sign()],0).T
    assert ans[valid,k].sum()==0 and ans[valid,k+4].sum()==0 and ans[valid,k+8].sum()==0
    mass=torch.stack([torch.ones_like(loss),have,valid,loss,loss*valid],1)
    row=torch.cat([mass,ans*valid[:,None]],1)
    return row.new_zeros((len(b),row.size(1))).index_add_(0,i,row)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    axes=io.OUT/'redraw_contrast.npz';raw=np.load(axes)
    path=io.META/'redraw_contrast_q.pt';assert io.sha(path)==raw['features']
    H=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    q=c['q'].cuda();g=c['g'].cuda()
    torch.testing.assert_close(H['axes'][:,0].float(),q.cpu(),rtol=1e-5,atol=1e-6)
    D=torch.cat([tangent(H['R'][i:i+64,:2].cuda(),q[i:i+64]) for i in range(0,len(q),64)])
    Q=rm.embed(q,T[0],mu,False);G=rm.embed(g,T[1],mu,False)
    label=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    y=label[torch.as_tensor(r['s'],device='cuda',dtype=torch.long)];out=[]
    for i in range(0,len(q),64):
        a=slice(i,i+64);b=q[a]@g.T; z=Q[a]@G.T
        h=(D[a]@g.double().T).permute(1,0,2)
        P=torch.stack([b.double(),z.double(),*h]);same=y[a,None]==label[None]
        out.append(torch.stack([brackets(P,k,same) for k in (0,1)],1))
        if i%4096==0:print(i,flush=True)
    X=torch.cat(out);V=X.new_zeros((25,2,19))
    data=torch.cat([X[:,:,:5],(X[:,:,2:3]>0).double(),X[:,:,3:4]/X[:,:,:1],X[:,:,5:]/X[:,:,2:3].clamp_min(1)],2)
    V.index_add_(0,y,data)
    np.savez_compressed(io.OUT/'role_boundary.npz',x=V.cpu().numpy(),n=y.bincount().cpu().numpy(),code=io.sha(__file__),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),axes=io.sha(axes),gpu=torch.cuda.get_device_name())
    print('done',V.sum(0))
if __name__=='__main__':run()
