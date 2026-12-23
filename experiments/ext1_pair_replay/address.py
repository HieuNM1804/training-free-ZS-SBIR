"""Probe existing block-11 attention rows. Never change model input, values or ranking."""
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
        a=unit(old['attention'][sl].cuda().double().mean(1)*flat);u=unit(flat.double())
        target=unit(p*(~flat[:,None]));avg=u[:,None]@target;dest=a[:,None]@target
        order=(torch.rand(len(b),32,49,device='cuda',generator=rng)+2*(~flat[:,None])).argsort(-1)
        weights=a[:,None].expand_as(order).gather(2,order).gather(2,flat.logical_not().long().argsort(dim=-1,stable=True).argsort(-1)[:,None].expand_as(order))
        assert (weights.sort(-1).values-a.sort(-1).values[:,None]).abs().max()<1e-10
        assert not (weights*(~flat[:,None])).any()
        shuffled=weights@target
        zink=ink[:,None]
        cols=[flat.sum(1), (u*tv(target,avg)).sum(1),tv(dest,avg)[:,0],tv(dest,zink)[:,0],
              tv(avg,zink)[:,0],tv(shuffled,zink).mean(1),tv(shuffled,avg).mean(1)]
        rows.append(torch.stack(cols,1).cpu())
        if j%64==0:print(j,err,flush=True)
    t=torch.cat(rows).numpy()
    assert err<1e-6 and t.shape==(14179,7) and np.isfinite(t).all()
    np.savez(io.OUT/'address.npz',values=t,err=err,code=io.sha(__file__),sketch=meta['tensors']['sketch'])
    print('ready',t.mean(0),flush=True)

if __name__=='__main__':run()
