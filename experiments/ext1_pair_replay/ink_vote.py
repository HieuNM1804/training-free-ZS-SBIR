"""Source-excluded prototype diagnostic after single-image feature extraction."""
import torch,numpy as np
from torch.nn.functional import normalize,one_hot
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch');rows=[];err=0.
    g=freeze.source('photo')[0]['visual'].cuda().double();_,gl,src=io.labels();gl=gl.cuda();src=src.cuda()
    proto=torch.stack([g[gl==i].mean(0) for i in range(25)]);counts=gl.bincount()
    for l in range(0,len(v),64):
        sl=slice(l,l+64);t=v[sl].cuda();a=old['attention'][sl].cuda();edge=old['edge'][sl].cuda()>0
        def read(x):return freeze.linear(x.transpose(1,2).reshape(len(t),49,768),op).double()
        m=read(t*a[:,:,:,None]);m=m/m.sum(1).norm(dim=-1)[:,None,None];q=m.sum(1)
        err=max(err,float((q-old['visual'][sl].cuda()).abs().max()))
        f=normalize(m,dim=2);u=normalize(read(t),dim=2)
        ix=src[sl];y=gl[ix];r=torch.arange(len(t),device='cuda');p=proto.repeat(len(y),1,1)
        p[r,y]=(proto[y]*counts[y,None]-g[ix])/(counts[y,None]-1)
        cls=(f@p.transpose(1,2)).argmax(2);win=cls==y[:,None]
        axis=p[r,y]-(proto.sum(0)-proto[y])/24
        def margin(x):return (x*axis[:,None]).sum(-1)
        def stats(h):
            n=h.sum(1);den=(n*(n-1)).clamp_min(1)
            def avg(x):return (x*h).sum(1)/n.clamp_min(1)
            def agree(x):
                b=x*h[:,:,None];return (b.sum(1).square().sum(1)-b.square().sum((1,2)))/den
            return torch.stack([n,avg(win.double()),avg(margin(f)),(margin(m)*h).sum(1),agree(f),agree(one_hot(cls,25).double()),avg(margin(u))],1)
        rows.append(torch.stack([stats(edge),stats(~edge)],1))
    x=torch.cat(rows);print(err,x.mean(0),flush=True);assert err<2e-6
    np.savez_compressed(io.OUT/'ink_vote.npz',x=x.cpu().numpy(),err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
