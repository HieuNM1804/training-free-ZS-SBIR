"""Checkpoint-only ink intercepts. References enter after the predictions are frozen."""
from pathlib import Path
import torch,numpy as np
from .head_pairs import io,freeze
from .flat_origin import read

@torch.inference_mode()
def run():
    io.setup()
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);model=reader.visual
    assert model.conv1.bias is None
    m,s=[torch.tensor(t,device='cuda') for t in (io.CLIP_MEAN,io.CLIP_STD)]
    k=model.conv1.weight.sum((-1,-2))@((1-m)/s)
    r=torch.stack([k,k*0])[:,None,:]+model.positional_embedding[None,1:]
    h=model.class_embedding+model.positional_embedding[0]
    t=model.ln_pre(torch.cat([h.expand(2,1,-1),r],1)).transpose(0,1)
    for block in reader.blocks[:-1]:t=block(t)
    B=io.fixed.read(reader,t[1:],io.fixed.filters(reader)).double()
    assert (B.norm(dim=1)-1).abs().max()<1e-6 and B.shape==(2,512)
    v,old,op,log=freeze.cached('sketch');q=old['visual'].cuda().double();f=[]
    for i in range(0,len(v),64):
        sl=slice(i,i+64)
        f.append(read(v[sl].cuda(),old['attention'][sl].cuda(),old['edge'][sl].cuda(),op)[1].double())
    alpha=B@q.T;est=alpha[:,:,None]*B[:,None];flat=torch.cat(f)
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    z=q.new_zeros(len(ids),512);z.index_add_(0,j,q/j.bincount()[j,None])
    u=torch.stack([z[c==i].mean(0) for i in range(25)])
    T=((u.sum(0)-u[c]+(100*u[c]-z)/99)/25)[j]
    g=freeze.source('photo')[0]['visual'].cuda().double();g-=g.mean(0)
    gc=torch.stack([g[gl==i].mean(0) for i in range(25)])[gl]
    out=[]
    for m in [g,gc,g-gc]:
        H=m.T@m/len(g)
        def power(a):return ((a@H)*a).sum(-1)
        opt=(B@H@T.T)/power(B)[:,None]
        out.append(torch.stack([power(T),power(flat-T),*power(est-T),*power(opt[:,:,None]*B[:,None]-T)]))
    x=torch.stack(out);print(x.mean(2),flush=True)
    np.savez_compressed(io.OUT/'ink_axis.npz',x=x.cpu().numpy(),alpha=alpha.cpu().numpy(),code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())

if __name__=='__main__':run()
