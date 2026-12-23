"""Audit propagation of rounding in a known full text map. No retrieval changes."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def one(X,T,mu):
    Z=rm.embed(X,T,mu,False);T=T.double();mu=mu.double()
    A=T-T.mean(0);gram=A.T@A
    spec,U=torch.linalg.eigh(gram)
    solver=torch.linalg.solve(gram,A.T).T.contiguous()
    singular=torch.linalg.vector_norm(A@U[:,:3],dim=0)
    torch.testing.assert_close(singular,spec[:3].sqrt(),atol=1.e-8,rtol=1.e-6)
    total=torch.zeros(3,5,dtype=torch.double,device='cuda')
    for l in range(0,len(X),256):
        sl=slice(l,l+256);v=X[sl].double()
        exact=(100*(v@T.T)+mu.log()).softmax(1)*(mu.min()/mu).sqrt()
        for j,z in enumerate([Z[sl].double(),exact.float().double(),exact]):
            assert z.min()>0
            t=z.log()-.5*mu.log()
            e=(t-t.mean(1,keepdim=True))@solver/100-v
            norm=e.norm(dim=1)
            total[j,0]+=norm.square().sum()
            total[j,1]=torch.maximum(total[j,1],norm.max())
            total[j,2:]+=(e@U[:,:3]).square().sum(0)
    total[:,2:]/=total[:,:1]
    total[:,0]/=len(X)
    return total.cpu().numpy(),U[:,0],singular.cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q,a,qs=one(c['q'].cuda(),T[0],mu);print(q,flush=True)
    g,b,gs=one(c['g'].cuda(),T[1],mu);print(g,flush=True)
    np.savez_compressed(io.OUT/'code_precision.npz',q=q,g=g,qs=qs,gs=gs,alignment=float(abs(a@b)),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
