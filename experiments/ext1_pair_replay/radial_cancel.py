"""Dispersion of frozen photo messages, measured without gallery statistics."""
from .mass import io,freeze,torch,np,normalize

@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('photo');op={k:t.double() for k,t in op.items()};rows=[]
    for l in range(0,len(v),128):
        sl=slice(l,l+128);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
        z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
        p=z.norm(dim=2);assert p.min()>0;p/=p.sum(1,keepdim=True);u=normalize(z,dim=2)
        h=p.square().sum(1);k=1-(p[...,None]*u).sum(1).square().sum(1)
        d=k/(1-h);cos=u@u.mT
        torch.testing.assert_close(k,(((1-cos)@p[...,None]).squeeze(2)*p).sum(1),atol=1e-10,rtol=0)
        rows.append(torch.stack([d,h,k],1).cpu())
    np.savez_compressed(io.OUT/'radial_cancel.npz',a=torch.cat(rows).numpy(),photo=meta['sha256'],code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
