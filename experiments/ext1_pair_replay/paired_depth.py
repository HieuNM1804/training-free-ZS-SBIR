"""Paired equal-coordinate contextual readouts. Ext-1 only."""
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
    rows=[];masks=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        sl=slice(64*j,64*j+len(b));x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        h=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
        states=[z[1:].transpose(0,1)]
        for layer in reader.blocks[:-1]:
            z=z+layer.attention(layer.ln_1(z));states.append(z[1:].transpose(0,1))
            z=z+layer.mlp(layer.ln_2(z));states.append(z[1:].transpose(0,1))
        err=max(err,float((io.fixed.read(reader,z[1:],bank)-old['visual'][sl].cuda()).abs().max()))
        patch=x.unfold(2,32,32).unfold(3,32,32).permute(0,2,3,1,4,5).reshape(len(b),49,-1)
        lo=patch.amin(2);hi=patch.amax(2);masks.append(torch.stack([lo==1,hi>lo],1))
        rows.append(torch.stack([(F.normalize(read(ln(states[k])),dim=-1).double()@proto.T).float() for k in [0,1,6,12,18,22]],1))
        if j%64==0:print(j,err,flush=True)
    assert err<1e-5
    v=torch.cat(rows);w=torch.cat(masks);y=gl[src];i,j=torch.triu(src[:,None]==src[None,:],diagonal=1).nonzero(as_tuple=True)
    pairs=torch.stack([i,j],1);assert len(i)==35852
    mask=w[i]&w[j];cnt=mask.sum(2);delta=[];wins=[]
    for l in range(0,len(i),96):
        sl=slice(l,l+96);both=pairs[sl];z=v[both].double();pos=mask[sl].double()
        a=torch.einsum('bkp,bitpc->bkitc',pos,z)/cnt[sl,:,None,None,None].clamp_min(1)
        true=y[i[sl]];inc=torch.arange(25,device='cuda')[None,:]!=true[:,None]
        neg=a.movedim(-1,1)[inc].reshape(len(both),24,2,2,6).movedim(1,-1)
        if l==0:print('shape',neg.shape,flush=True)
        x0=neg[...,None];x1=neg[...,None,:]
        r=2*(x0>x1).sum(-1)+(x0==x1).sum(-1)-1
        delta.append((r[:,:,0]-r[:,:,1]).to(torch.int8))
        wins.append((a.argmax(-1)==true[:,None,None,None]).byte())
    out=torch.cat(delta);print('covered',int((cnt.min(1).values>0).sum()),'input',out[:,0,0].abs().max(),flush=True)
    np.savez_compressed(io.OUT/'paired_depth.npz',pairs=pairs.cpu().numpy(),cnt=cnt.cpu().numpy(),dx=out.cpu().numpy(),wins=torch.cat(wins).cpu().numpy(),y=y.cpu().numpy(),err=err,code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
