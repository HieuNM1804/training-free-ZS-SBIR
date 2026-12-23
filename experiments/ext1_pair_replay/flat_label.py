"""Project isolated flat-cell messages on a held-source-out photo label contrast."""
from .head_pairs import io,freeze
from .flat_origin import read
import numpy as np,torch

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch');a=[];b=[];sizes=[]
    for i in range(0,len(v),64):
        sl=slice(i,i+64);t=v[sl].cuda();w=old['attention'][sl].cuda()
        _,r,_=read(t,w,old['edge'][sl].cuda(),op);b.append(r.double())
        n=freeze.pool(t,w,op).norm(dim=1,keepdim=True);sizes.append(n.double())
        a.append((freeze.linear(t.mean(2).flatten(1),op)/n).double())
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda();l=gl.cuda()
    g=freeze.source('photo')[0]['visual'].cuda().double()
    q=old['visual'].cuda().double();f=torch.cat(b);n=torch.cat(sizes);u=torch.cat(a)
    gc=torch.stack([g[l==k].mean(0) for k in range(25)])
    h=l.bincount()[c,None]
    axis=(gc[c]*h-g[ids])/(h-1)-(gc.sum(0)-gc[c])/24
    def source(t):
        return t.new_zeros(len(ids),t.size(1)).index_add_(0,j,t/j.bincount()[j,None])
    def ref(t):
        z=source(t);m=torch.stack([z[c==k].mean(0) for k in range(25)])
        local=(m[c]*100-z)/99
        return ((m.sum(0)-m[c]+local)/25)[j],local[j]
    eu,_=ref(u);ef,sf=ref(f);nn=source(n)[j]
    rows=torch.stack([(r*axis[j]).sum(1) for r in (q,f,u,eu,ef,sf,f*n/nn,q*n/nn)],1)
    assert rows.isfinite().all()
    print(rows.mean(0),flush=True)
    np.savez_compressed(io.OUT/'flat_label.npz',x=rows.cpu().numpy(),code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name(),ids=src.numpy(),cls=gl[src].numpy())
if __name__=='__main__':run()
