"""One-query-class deletion with the full Ext-1 gallery. Directly sum per-photo minima."""
from . import role_biflip as bf
from .role_biflip import ranks,load,nt,rm,io,torch,np

def matrices(x,z,P,N,last):
    m=len(P);S=x[:,P].cuda();T=z[:,P].cuda()
    r0,k0,rank0=ranks(x,P,N);r1,k1,rank=ranks(z,P,N)
    j=torch.arange(1,m+1,device='cuda',dtype=torch.double)
    f=(j/(m*r0*r1)).cumsum(1);f=torch.nn.functional.pad(f,(1,0))
    w=f.gather(1,k1)-f.gather(1,k0)
    delta=(j/r1-j/r0).mean(1)
    torch.testing.assert_close(w.sum(1),delta,atol=1e-9,rtol=0)
    weight=(w.abs()/(k1-k0).abs().clamp_min(1)).float()
    j0=rank0.argsort(1).argsort(1)+1;own=1./(m*(m+rank0-j0).float())
    if last:
        j1=rank.argsort(1).argsort(1)+1;lower=1./(m*(m+rank-j1).float())
    X=x.cuda();Z=z.cuda()
    for i in range(0,len(N),96):
        l=slice(i,i+96);A=S[:,:,None];B=T[:,:,None]
        C=X[:,N[l]][:,None,:];D=Z[:,N[l]][:,None,:]
        def dot(mask):return (mask*weight[:,None,l]).sum(0)
        out=[dot((A<C)&(B>D)),dot((A>C)&(B<D))]
        out.append(((A<C)*own[:,:,None]).sum(0))
        if last:
            u=(B<D)*lower[:,:,None];out.extend([u.sum(0),(u*(A<C)).sum(0),(u*(A>C)).sum(0)])
        yield N[l],torch.stack(out),delta


@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    g=torch.from_numpy(r['g']).long();y=g[torch.from_numpy(r['s']).long()]
    groups=[(g==i).nonzero().flatten() for i in range(25)]
    z,ap=load('z',c,T,mu,y,g);data={};means=[float(ap.mean())]
    for tag in ['R','W0','h']:
        x,a=load(tag,c,T,mu,y,g);means.append(float(a.mean()));last=tag=='R'
        mat=torch.zeros((6 if last else 3,len(g),len(g)),device='cuda')
        for i,P in enumerate(groups):
            N=(g!=i).nonzero().flatten();q=(y==i)
            for J,vals,delta in matrices(x[q],z[q],P,N,last):mat[:,P[:,None],J[None,:]]=vals
            torch.testing.assert_close(delta.cpu(),ap[q]-a[q],atol=5e-7,rtol=0)
        u=mat.new_zeros((25,25,len(mat)),dtype=torch.double)
        for i,I in enumerate(groups):
            for j,J in enumerate(groups[:i]):
                v=mat[:,I[:,None],J[None,:]];w=mat[:,J[:,None],I[None,:]]
                u[i,j]=torch.minimum(v,w.transpose(1,2)).sum((1,2),dtype=torch.double)
        data[tag]=u.cpu().numpy();print(tag,u.sum((0,1)).tolist(),flush=True);del mat,x
    np.savez_compressed(io.OUT/'role_biflip_loo.npz',**data,ap=means,counts=np.bincount(y),code=io.sha(__file__),src=io.sha(bf.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
