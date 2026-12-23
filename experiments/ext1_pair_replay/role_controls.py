"""Negative controls with the same empirical distribution of token priors."""
from . import role_prior as rp,native_ties as nt
from .radial import torch,np,io,metric

def match(v,keys):
    z=v.sort().values;order=keys.argsort(stable=True);u=keys[order]
    _,inv,n=torch.unique_consecutive(u,return_inverse=True,return_counts=True)
    pooled=torch.zeros_like(n,dtype=torch.double).scatter_add_(0,inv,z.double())/n
    out=torch.empty_like(v);out[order]=pooled[inv].float()
    return out

def independent(T,U,rows):
    values=[]
    # Direct distances, distinct from the dot-product code used to obtain the MVP.
    for l in range(0,len(T),256):
        Z=T[l:l+256];x=(-50*torch.cdist(Z,U).square())
        ix=rows[l:l+len(Z)];j=torch.where(ix>=0)[0];x[j,ix[j]]=-torch.inf
        values.append(x.logsumexp(1)-(len(U)-(ix>=0).long()).double().log())
    return torch.cat(values)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    path=io.OUT/'role_prior.npz';result=np.load(path)
    assert result['code']==io.sha(rp.__file__)
    same=rp.same_ids();T=c['N'].cuda();O=c['W'].cuda()
    z=(T[0].double()-T[1].double())/(2.**.5)
    u=(O[0].double()-O[1].double())/(2.**.5)
    ids=torch.arange(len(z),device=z.device)
    D=(independent(z,u,same)-independent(z,z,ids)).float()
    err=(D.cpu()-torch.as_tensor(result['Dprior'])).abs().max().item()
    assert err<1.e-6
    z=z.norm(dim=1,keepdim=True);u=u.norm(dim=1,keepdim=True)
    L=rp.log_density(z,u,same)-rp.log_density(z,z,ids)
    lp={'D':D,'M':match(D,torch.from_numpy(result['Mprior']).cuda()),'L':match(D,L),
        'B':match(D,-ids),'S':match(D,torch.tensor(np.random.default_rng(42).permutation(len(ids)),device='cuda'))}
    out={};gl=torch.from_numpy(r['g']);s=torch.from_numpy(r['s']);y=gl[s];gd=gl.cuda()
    for k,h in lp.items():
        Q=rp.embed(c['q'].cuda(),T[0],h);G=rp.embed(c['g'].cuda(),T[1],h)
        stats=[]
        for l in range(0,len(Q),64):
            sl=slice(l,l+64);sim=Q[sl]@G.T
            bounds=nt.bounds(sim,gd==y[sl,None].cuda())
            a=metric.evaluate.batched_metrics(sim.cpu(),y[sl],gl,0,100)
            stats.append(torch.cat([a.double(),bounds.cpu()],1))
        out[k]=torch.cat(stats).numpy()
        out[k+'log']=h.cpu().numpy()
        out[k+'q']=Q.argmax(1).cpu().numpy();out[k+'g']=G.argmax(1).cpu().numpy()
        print(k,err,out[k].mean(0),flush=True)
        del Q,G
    np.savez_compressed(io.OUT/'role_controls.npz',**out,err=err,ref=io.sha(path),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
