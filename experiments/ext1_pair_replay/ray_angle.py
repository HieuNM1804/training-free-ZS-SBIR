from .tied_exact import io,freeze,torch,np,normalize
@torch.inference_mode()
def run():
 io.setup();v,o,op,meta=freeze.cached('sketch');rows=[]
 for l in range(0,len(v),64):
    sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);B=len(a)
    m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
    idx=b.argsort(dim=1,descending=True,stable=True)
    R=(m/b.double()[...,None]).gather(1,idx[:,:,None].expand_as(m)).cumsum(1)
    dirs=normalize(torch.cat([R,m],1),dim=2);f=normalize(o['visual'][sl].cuda().double(),dim=1)
    rows.append((dirs@f[:,:,None]).squeeze(-1).cpu())
 np.savez_compressed(io.OUT/'ray_angle.npz',x=torch.cat(rows).numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()