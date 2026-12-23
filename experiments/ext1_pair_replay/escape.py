"""Bound signed sensitivity without changing the representation. Never change model input, values or ranking."""
from pathlib import Path
import numpy as np
import torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

def unit(x): return x/x.sum(-1,keepdim=True).clamp_min(1e-30)
def tv(a,b):return .5*(a-b).abs().sum(-1)

@torch.inference_mode()
def run():
    io.setup();old,meta=freeze.source('sketch');files=io.paths()[0]
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v,bank=reader.visual,io.fixed.filters(reader)
    mu,sd=[torch.tensor(k,device='cuda')[:,None,None] for k in (io.CLIP_MEAN,io.CLIP_STD)]
    rng=torch.Generator(device='cuda').manual_seed(42);rows=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        sl=slice(64*j,64*j+len(b));x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        y=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)+v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:10]:z=layer(z)
        layer=reader.blocks[10];att=layer.attn;h=layer.ln_1(z[1:]).transpose(0,1)
        q,k,_=torch.nn.functional.linear(h,att.in_proj_weight,att.in_proj_bias).reshape(len(b),49,3,12,64).permute(2,0,3,1,4)
        p=((q@k.transpose(-1,-2))/8).softmax(-1).mean(1).double()
        f=io.fixed.read(reader,layer(z)[1:],bank).cpu();err=max(err,float((f-old['visual'][sl]).abs().max()))
        ink=unit(old['edge'][sl].cuda().double());flat=ink==0
        p=unit(p)
        u=unit(flat.double()); assert ((flat.sum(1)>0)&(flat.sum(1)<49)).all()
        w=old['attention'][sl].cuda().double()*flat[:,None]
        w=torch.cat([w,w.mean(1,keepdim=True)],dim=1)
        mass=w.sum(-1,keepdim=True)
        delta=w-mass*u[:,None]
        R=p*(~flat[:,None]); Q=p*flat[:,None]
        T=unit(R);centroid=u[:,None]@T
        rho=(tv(T,centroid)*flat).amax(-1,keepdim=True)
        diam=(torch.cdist(T,T,p=1)*flat[:,:,None]*flat[:,None,:]).amax((1,2))[:,None]*.5
        bound=diam*delta.abs().sum(-1)*.5
        cols=[mass.squeeze(2),bound,delta.abs().sum(-1)*.5]
        signed=torch.zeros_like(delta)
        for step in range(1,33):
            signed=signed+delta@R
            delta=delta@Q
            if step in (8,32):
                center=signed+delta.sum(-1,keepdim=True)*centroid
                radius=delta.abs().sum(-1)*rho
                total=center.abs().sum(-1)*.5
                lo=(total-radius).clamp_min(0)
                hi=torch.minimum(bound,total+radius)
                assert (lo<=hi+1e-10).all()
                cols.extend([lo,hi])
        rows.append(torch.stack(cols,2).cpu())
        if j%64==0:print(j,err,flush=True)
    t=torch.cat(rows).numpy()
    assert err<1e-6 and t.shape==(14179,13,7) and np.isfinite(t).all()
    np.savez(io.OUT/'escape.npz',values=t,err=err,code=io.sha(__file__),sketch=meta['tensors']['sketch'])
    print('done',t[:,:12].mean((0,1)),flush=True)

if __name__=='__main__':run()
