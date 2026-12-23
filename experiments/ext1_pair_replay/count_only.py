"""Source-excluded prototype diagnostic after single-image feature extraction."""
import torch,numpy as np
from torch.nn.functional import normalize,one_hot
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    from experiments.ext1_visual_error_audit.mvp import score
    rng=torch.Generator(device='cuda').manual_seed(42)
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
        yes=win&edge;n=yes.sum(1)
        rand=torch.rand(edge.shape,device='cuda',generator=rng).masked_fill(~edge,2.).argsort(1).argsort(1)<n[:,None]
        assert (rand.sum(1)==n).all() and not (rand&~edge).any()
        def eval_mask(mask):
            vec=normalize(torch.where(n[:,None]>0,(m*mask[:,:,None]).sum(1),q)).float()
            return score.evaluate.batched_metrics((vec@g.float().T).cpu(),y.cpu(),gl.cpu(),0,100)[:,0]
        top=a.mean(1).masked_fill(~edge,-1).argsort(dim=1,descending=True,stable=True).argsort(1)<n[:,None]
        assert (top.sum(1)==n).all() and not (top&~edge).any()
        rows.append(torch.stack([n.cpu(),eval_mask(top),(top&yes).sum(1).cpu()],1))
    x=torch.cat(rows);print(err,x.mean(0),flush=True);assert err<2e-6
    np.savez_compressed(io.OUT/'count_only.npz',x=x.numpy(),err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()

