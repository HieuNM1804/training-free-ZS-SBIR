"""Preactivation and gate effects for MLP writes with endpoint divisors. Ext-1 only."""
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
    rows=[];err=0.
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
        axis=((proto[y]*n-g[ix])/(n-1)-(proto.sum(0)-proto[y])/24).float()
        def margins(x):return (mask@((x*axis[:,None]).sum(-1).unsqueeze(2))).squeeze(2)
        out=[]
        for idx in (20,22):
            layer=reader.blocks[idx//2-1];mlp=layer.mlp
            pre=mlp.c_fc(layer.ln_2(states[idx-1]));gate=torch.sigmoid(1.702*pre);f=pre*gate
            paper=mask[:,1:2];assert (paper.sum(2)>.99).all()
            b=paper@pre;h=paper@gate;avg=paper@f
            def evaluate_write(u):
                return margins(read((u-u.mean(-1,keepdim=True))*gain)/length)
            def part(code):return evaluate_write(F.linear(code,mlp.c_proj.weight))
            out.append(torch.stack([evaluate_write(mlp.c_proj(f)),part(avg),evaluate_write(mlp.c_proj.bias),
                part(pre*h-avg),part(f-pre*h),part(f-b*gate),part(b*gate-avg),part(pre*.5),part(f-pre*.5)],-1))
        rows.append(torch.stack(out,dim=1).cpu())
        if j%64==0:print('sketch',j,err,flush=True)
    assert err<1e-5
    x=torch.cat(rows).numpy();ref=np.load(io.OUT/'ink_write.npz')['x'][...,0]
    check=max(np.max(np.abs(x[...,ks].sum(-1)-ref)) for ks in [[0],[1,2,3,4],[1,2,5,6],[2,7,8]])
    print(x.shape,err,check,flush=True);assert check<1e-5
    np.savez_compressed(io.OUT/'ink_gate.npz',x=x,err=err,code=io.sha(__file__),cache=meta['tensors']['sketch'],gpu=torch.cuda.get_device_name(),ref=io.sha(io.OUT/'ink_write.npz'))

if __name__=='__main__':run()
