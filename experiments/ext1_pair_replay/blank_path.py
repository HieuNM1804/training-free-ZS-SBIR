"""Trace values along paths not visiting edge-bearing tokens in a single real forward pass."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .head_pairs import io,freeze


def splitln(layer,z,u,mask):
    scale=layer.weight*torch.rsqrt(z.var(-1,correction=0,keepdim=True)+layer.eps)
    return ((u-u.mean(-1,keepdim=True))*scale+layer.bias)*mask


def trace(block,z,u,mask,check):
    att=block.attn
    t=block.ln_1(z)
    b,n,w=z.shape
    def heads(v): return v.view(b,n,12,64).transpose(1,2)
    q,k,v=map(heads,F.linear(t,att.in_proj_weight,att.in_proj_bias).chunk(3,-1))
    h=(q@k.transpose(-1,-2)/8).softmax(-1)
    def mix(v,scale):
        return F.linear((h@v).transpose(1,2).reshape(b,n,w),att.out_proj.weight,att.out_proj.bias*scale)
    W=att.in_proj_weight[1536:]; bias=att.in_proj_bias[1536:]
    val=heads(F.linear(splitln(block.ln_1,z,u,mask),W,bias)*mask)
    x=z+mix(v,1);p=(u+mix(val,1))*mask
    if check:
        other=heads(F.linear(t-splitln(block.ln_1,z,u,mask),W)+bias*(1-mask))
        second=z-u+mix(other,0)+(u+mix(val,1))*(1-mask)
        torch.testing.assert_close(p+second,x,atol=2e-4,rtol=2e-5)
    a=block.mlp.c_fc; w=block.mlp.c_proj
    h=a(block.ln_2(x));gate=torch.sigmoid(1.702*h)
    u0=splitln(block.ln_2,x,p,mask)
    y=x+w(h*gate);p_next=(p+w(a(u0)*gate))*mask
    if check:
        ho=F.linear(block.ln_2(x)-u0,a.weight)+a.bias*(1-mask)
        rhs=x-p+F.linear(ho*gate,w.weight)+w.bias*(1-mask)
        torch.testing.assert_close(p_next+rhs,y,atol=3e-4,rtol=3e-5)
    return y,p_next

@torch.inference_mode()
def run():
    io.setup();old,log=freeze.source('sketch');files=io.paths()[0]
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v,bank=reader.visual,io.fixed.filters(reader)
    mu,sd=[torch.tensor(k,device='cuda')[:,None,None] for k in (io.CLIP_MEAN,io.CLIP_STD)]
    last=reader.blocks[-1];proj=last.attn.in_proj_weight[1536:]
    op={'out':last.attn.out_proj.weight,'gain':v.ln_post.weight,'proj':v.proj}
    rows=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        sl=slice(64*j,64*j+len(b));x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        y=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)+v.positional_embedding)
        blank=(old['edge'][sl].cuda()==0).float()[:,:,None]
        mask=F.pad(blank,(0,0,1,0),value=1.)
        u=z*mask
        for block in reader.blocks[:-1]:z,u=trace(block,z,u,mask,j==0)
        t=last.ln_1(z[:,1:]);h=splitln(last.ln_1,z[:,1:],u[:,1:],blank)
        a=F.linear(t,bank).transpose(1,2).softmax(-1)
        val=F.linear(t,proj).view(len(b),49,12,64).transpose(1,2)
        q=freeze.pool(val,a,op)
        err=max(err,float((F.normalize(q)-old['visual'][sl].cuda()).abs().max()))
        count=blank.sum(1).clamp_min(1)
        inputs=torch.stack([t.mean(1),(t*blank).sum(1)/count,h.sum(1)/count,last.ln_1.bias.expand(len(b),-1)])
        rows.append((freeze.linear(F.linear(inputs,proj),op)/q.norm(dim=1,keepdim=True)).double())
        if j%60==0: print(j,err,flush=True)
    assert err<1e-5
    U=torch.cat(rows,1);assert torch.isfinite(U).all()
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    avg=U.new_zeros(4,len(ids),512);avg.index_add_(1,j,U/j.bincount()[j,None])
    cls=torch.stack([avg[:,c==k].mean(1) for k in range(25)],1)
    e=((cls.sum(1,keepdim=True)-cls[:,c]+(100*cls[:,c]-avg)/99)/25)[:,j]
    g=freeze.source('photo')[0]['visual'].cuda().double();g=g-g.mean(0)
    H=(g.T@g)/len(g)
    def dot(a,b):return ((a@H)*b).sum(-1)
    target=e[0];energy=dot(target,target);power=dot(U,U);cross=dot(U,target)
    cos=cross/(power*energy).clamp_min(1e-30).sqrt()
    stats=torch.stack([energy.expand_as(power),dot(U-target,U-target),cos,
                       energy*(1-cos.clamp_min(0)**2),dot(e-target,e-target),power,dot(e,e)],-1)
    assert torch.isfinite(stats).all() and (stats[:,:,1]>=0).all()
    print(stats.mean(1),flush=True)
    np.savez_compressed(io.OUT/'blank_path.npz',x=stats.cpu().numpy(),code=io.sha(__file__),err=err,
                        cache=log['tensors']['sketch'],blank=(old['edge']==0).sum(1).numpy(),gpu=torch.cuda.get_device_name())

if __name__=='__main__':run()
