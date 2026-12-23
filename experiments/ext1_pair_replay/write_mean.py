"""Checkpoint-only mean writes. All reference features enter strictly after estimation."""
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from .head_pairs import io,freeze

def normal_mean(block,count):
    a=block.mlp.c_fc;w=block.mlp.c_proj;ln=block.ln_2
    u=a.weight.double()*ln.weight.double()
    mu=F.linear(ln.bias.double(),a.weight.double(),a.bias.double())
    sd=(u-u.mean(1,keepdim=True)).norm(dim=1)*(768/767)**.5
    x,p=np.polynomial.hermite.hermgauss(count)
    h=mu[:,None]+sd[:,None]*torch.tensor(2**.5*x,device='cuda')
    e=(h*torch.sigmoid(1.702*h))@torch.tensor(p/np.sqrt(np.pi),device='cuda')
    return F.linear(e,w.weight.double(),w.bias.double())

def directions(reader,op,mu,sd):
    v=reader.visual;core=[v.ln_pre.bias.double()];err=[]
    for layer in reader.blocks[:-1]:
        att=layer.attn
        val=F.linear(layer.ln_1.bias,att.in_proj_weight[1536:],att.in_proj_bias[1536:])
        mlp=normal_mean(layer,64);check=normal_mean(layer,128)
        err.append(float((mlp-check).norm()/check.norm()))
        core.extend([att.out_proj(val).double(),mlp])
    k=v.conv1.weight.sum((-1,-2))@((1-mu)/sd).flatten()
    white=v.ln_pre(v.positional_embedding[1:]+k).mean(0).double()
    a=reader.blocks[-1];op64={k:w.double() for k,w in op.items()}
    def last(t):return freeze.linear(F.linear(t,a.attn.in_proj_weight[1536:].double()),op64)
    def proj(t):return last((t-t.mean(1,keepdim=True))*a.ln_1.weight.double())
    full=torch.cat([proj(torch.stack(core+[white])),last(a.ln_1.bias.double())[None]])
    rand=np.linalg.qr(np.random.default_rng(42).normal(size=(768,25)))[0].T
    return full,proj(torch.tensor(rand,device='cuda')),max(err)

@torch.inference_mode()
def run():
    io.setup();old,log=freeze.source('sketch');files=io.paths()[0]
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v,bank=reader.visual,io.fixed.filters(reader)
    mu,sd=[torch.tensor(k,device='cuda')[:,None,None] for k in (io.CLIP_MEAN,io.CLIP_STD)]
    last=reader.blocks[-1];proj=last.attn.in_proj_weight[1536:]
    op={'out':last.attn.out_proj.weight,'gain':v.ln_post.weight,'proj':v.proj}
    D,R,conv=directions(reader,op,mu,sd);print('quadrature',conv,flush=True)
    common=torch.stack([D[:23].sum(0),D[-1]])
    rows=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        sl=slice(64*j,64*j+len(b));x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        y=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)+v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:-1]:z=layer(z)
        h=z[1:].transpose(0,1);t=last.ln_1(h)
        a=F.linear(t,bank).transpose(1,2).softmax(-1)
        val=F.linear(t,proj).view(len(b),49,12,64).transpose(1,2)
        q=freeze.pool(val,a,op);n=q.norm(dim=1,keepdim=True)
        blank=(old['edge'][sl].cuda()==0).float()[:,:,None]
        inputs=torch.stack([t.mean(1),(t*blank).sum(1)/blank.sum(1).clamp_min(1)])
        u,f=freeze.linear(F.linear(inputs,proj),op)/n
        inv=torch.rsqrt(h.var(-1,correction=0)+last.ln_1.eps).mean(1,keepdim=True)
        est=(inv*common[0]+common[1])/n
        err=max(err,float((F.normalize(q)-old['visual'][sl].cuda()).abs().max()))
        rows.append(torch.stack([u,F.normalize(q),f,est]).double())
        if j%90==0:print(j,err,flush=True)
    assert err<1e-5
    u,s,f,est=torch.cat(rows,1);T=torch.stack([u,s])
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    avg=T.new_zeros(2,len(ids),512);avg.index_add_(1,j,T/j.bincount()[j,None])
    cls=torch.stack([avg[:,c==k].mean(1) for k in range(25)],1)
    T=((cls.sum(1,keepdim=True)-cls[:,c]+(100*cls[:,c]-avg)/99)/25)[:,j]
    g=freeze.source('photo')[0]['visual'].cuda().double();g-=g.mean(0)
    gc=torch.stack([g[gl==k].mean(0) for k in range(25)])[gl]
    rows=[];orth=0.
    for z in (g,gc,g-gc,None):
        H=g.new_zeros(512,512).fill_diagonal_(1.) if z is None else z.T@z/len(z)
        def power(a):return ((a@H)*a).sum(-1)
        def ideal(B):
            nonlocal orth
            diff=T-((T@H@B.T)@torch.linalg.pinv(B@H@B.T,hermitian=True))@B
            orth=max(orth,float((diff@H@B.T).abs().max()))
            return power(diff)
        rows.append(torch.stack([power(T),power(T-f),power(T-est),ideal(common),ideal(D),ideal(R)]))
    x=torch.stack(rows);print(x.mean(-1),orth,flush=True)
    np.savez_compressed(io.OUT/'write_mean.npz',x=x.cpu().numpy(),err=err,conv=conv,orth=orth,code=io.sha(__file__),cache=log['tensors']['sketch'],gpu=torch.cuda.get_device_name())

if __name__=='__main__':run()
