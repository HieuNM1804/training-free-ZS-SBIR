"""Per-image diagnostics for both existing readouts before signed root."""
from .mass import io,freeze,torch,np,normalize

def extract(role):
    v,o,op,meta=freeze.cached(role);op={k:t.double() for k,t in op.items()};rows=[]
    for k in range(0,len(v),128):
        sl=slice(k,k+128); V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
        Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
        b=A.mean(1);e=Z.square().sum(2);u=normalize(Z,dim=2)
        assert e.min()>0 and b.min()>0
        w=torch.stack((e,e/b),1);w=w/w.sum(2,keepdim=True)
        r=((w@(u@u.mT).square())*w).sum(2,keepdim=True)
        rows.append(torch.cat([w.sort().values,r],2).cpu())
    return torch.cat(rows).float().numpy(),meta['sha256']

@torch.inference_mode()
def run():
    io.setup();q,sketch=extract('sketch');p,photo=extract('photo');_,gl,s=io.labels()
    np.savez_compressed(io.OUT/'mass_profile.npz',q=q,p=p,gl=gl.numpy(),s=s.numpy(),sketch=sketch,photo=photo,code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
