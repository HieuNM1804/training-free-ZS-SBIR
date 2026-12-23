from .head_pairs import io,freeze,torch,np
from torch.nn.functional import normalize
@torch.inference_mode()
def run():
 io.setup();v,o,op,meta=freeze.cached('sketch');rows=[];err=0.
 for l in range(0,len(v),64):
    sl=slice(l,l+64);a=o['attention'][sl].cuda()
    m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
    m=m/m.sum(1).norm(dim=1)[:,None,None];f=m.sum(1)
    err=max(err,(f-o['visual'][sl].cuda()).abs().max().item())
    K=m@m.mT
    if l==0:
        q=m[:,0];r=f-m[:,0]-m[:,1]
        torch.testing.assert_close((q*r).sum(1),K[:,0,2:].sum(1))
    rows.append(K.cpu().float())
 assert err<1e-5
 np.savez_compressed(io.OUT/'self_pull.npz',x=torch.cat(rows).numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),err=err)
if __name__=='__main__':run()
