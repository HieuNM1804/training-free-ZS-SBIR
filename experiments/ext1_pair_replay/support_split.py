"""Endpoint replacement and exact two-factor ranking counterfactual. Single support in the control."""
from . import native_ties as nt, role_prior as rp
from .radial import torch,np,io,metric
@torch.inference_mode()
def run():
    io.setup();r,data=nt.cached();same=rp.same_ids();T=data['N'].cuda();O=data['W'].cuda()
    g=torch.tensor(r['g']);s=torch.tensor(r['s']);y=g[s];gl=g.cuda()
    extra=(same<0);shared=same[~extra]
    assert shared.unique().numel()==355
    torch.testing.assert_close(T[:,~extra],O[:,shared],rtol=0,atol=1.e-5)
    # Evaluate a single common vocabulary. No duplicate text IDs.
    bank=torch.cat([O,T[:,extra]],1);X=data['q'].cuda();Y=data['g'].cuda()
    def prob(u,t):return (100*(u@t.T)).softmax(1)
    G=prob(Y,bank[1]);Q=prob(X,bank[0]);out=[];limit=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=Q[sl]@G.T
        z=metric.evaluate.batched_metrics(v.cpu(),y[sl],g,0,100)
        if l%4096==0:
            verify=metric.metrics.evaluate_batch(list(zip(v.cpu(),y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(z,verify,rtol=0,atol=1e-6)
        out.append(z);limit.append(nt.bounds(v,y[sl,None].cuda()==gl))
    union=torch.cat(out).numpy();del G,Q
    print('union',union.mean(0,dtype=float),flush=True)
    def masses(images,table):
        # log partition of each image cancels in each softmax or as a constant over the gallery.
        z=(100*(images@table.T)).double()
        z-=z.amax(1,keepdim=True);z.exp_()
        return z[:,:601].contiguous(),z[:,601:].contiguous()
    # Preallocate separate arrays for stable memory consumption.
    A=torch.empty(len(Y),601,device='cuda',dtype=torch.double)
    B=torch.empty(len(Y),int(extra.sum()),device='cuda',dtype=torch.double)
    for l in range(0,len(Y),256):A[l:l+256],B[l:l+256]=masses(Y[l:l+256],bank[1])
    S=A[:,shared]
    old=A.sum(1);new=B.sum(1);only=S.sum(1)
    assert old.min()>0 and only.min()>0
    den=torch.arange(1,len(g)+1,device='cuda',dtype=torch.double);result=[]
    for l in range(0,len(X),256):
        sl=slice(l,l+256);a,b=masses(X[sl],bank[0])
        x=a@A.T;z=b@B.T;u=a[:,shared]@S.T
        def ap(v):
            order=v.argsort(dim=1,descending=True)
            ok=gl[order]==y[sl,None].cuda()
            return ((ok.cumsum(1)/den)*ok).sum(1)/ok.sum(1)
        result.append(torch.stack([ap(x/old),ap((x+z)/old),ap(x/(old+new)),ap((x+z)/(old+new)),ap((u+z)/(only+new))],1))
        if l%4096==0:print(l,flush=True)
    x=torch.cat(result).cpu().numpy()
    print('factorial',x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'support_split.npz',x=x,union=union,bounds=torch.cat(limit).cpu().numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),rp=io.sha(rp.__file__),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
