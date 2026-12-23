"""Check angular agreement of MLP updates at the same patch. Ext-1 only."""
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    io.setup();old,meta=freeze.source('sketch');files=io.paths()[0]
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v,bank=reader.visual,io.fixed.filters(reader)
    mu,sd=[torch.tensor(k,device='cuda')[:,None,None] for k in (io.CLIP_MEAN,io.CLIP_STD)]
    last=reader.blocks[-1];ln=last.ln_1;proj=last.attn.in_proj_weight[1536:]
    op={'out':last.attn.out_proj.weight,'gain':v.ln_post.weight,'proj':v.proj}
    g=freeze.source('photo')[0]['visual'].cuda().double();_,gl,src=io.labels();gl=gl.cuda();src=src.cuda()
    proto=torch.stack([g[gl==i].mean(0) for i in range(25)]);counts=gl.bincount()
    def read(x):return freeze.linear(F.linear(x,proj),op)
    val,_,_,log=freeze.cached('sketch');rows=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        sl=slice(64*j,64*j+len(b));x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        h=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
        states=[z[1:].transpose(0,1)]
        for layer in reader.blocks[:-1]:
            z=z+layer.attention(layer.ln_1(z));states.append(z[1:].transpose(0,1))
            z=z+layer.mlp(layer.ln_2(z));states.append(z[1:].transpose(0,1))
        err=max(err,float((io.fixed.read(reader,z[1:],bank)-old['visual'][sl].cuda()).abs().max()))
        end=states[-1];gain=ln.weight*torch.rsqrt(end.var(-1,correction=0,keepdim=True)+ln.eps)
        length=read(ln(end)).norm(dim=-1,keepdim=True)
        edge=(old['edge'][sl].cuda()>0);mask=torch.stack([edge,~edge],1).float()
        mask=mask/mask.sum(2,keepdim=True).clamp_min(1)
        ix=src[sl];y=gl[ix];n=counts[y,None]
        # Store class responses on real ink patches. Omit source in the positive mean only.
        out=[]
        centers=proto[None,:,:].expand(len(b),-1,-1).clone()
        centers[torch.arange(len(b),device='cuda'),y]=(proto[y]*n-g[ix])/(n-1)
        def write(k):
            delta=states[k]-states[k-1]
            return F.normalize(read((delta-delta.mean(-1,keepdim=True))*gain),dim=-1)
        gram=write(20)@write(22).mT
        same=gram.diagonal(dim1=1,dim2=2)
        without=(gram+gram.mT)*.5
        without=without.masked_fill(torch.eye(49,device='cuda',dtype=torch.bool)[None],0.)
        other=(without@edge.float()[:,:,None]).squeeze(-1)/(edge.sum(1,True)-1).clamp_min(1)
        a=old['attention'][sl].cuda()
        scores=torch.stack([same,other,a.mean(1)],2)
        # Labels enter only after the three statistics above.
        m=freeze.linear((val[sl].cuda()*a[...,None]).transpose(1,2).reshape(len(b),49,768),op).double()
        cls=(F.normalize(m,dim=-1)@centers.mT).argmax(-1)
        win=(cls==y[:,None])&edge;lose=(~win)&edge
        ok=win[:,:,None]&lose[:,None,:];diff=scores[:,:,None,:]-scores[:,None,:,:]
        auc=(((diff>0).float()+.5*(diff==0).float())*ok[...,None]).sum((1,2))/ok.sum((1,2))[:,None].clamp_min(1)
        rows.append(torch.cat([win.sum(1,True),lose.sum(1,True),auc],1).cpu())
        if j%64==0:print(j,err,flush=True)
    assert err<1e-5
    x=torch.cat(rows).numpy();print(x.shape,flush=True)
    np.savez_compressed(io.OUT/'write_pair.npz',x=x,err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
