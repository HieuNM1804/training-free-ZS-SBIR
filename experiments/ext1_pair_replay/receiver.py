"""Maximal common nonnegative attention across receivers. Ext-1, independent queries."""
from pathlib import Path
from .head_pairs import io,freeze,torch,np
from experiments.ext1_visual_error_audit.mvp import score
import torch.nn.functional as F

def read(t,a,val,att,op):
    qw,kw,_=att.in_proj_weight.chunk(3)
    q=F.linear(t,qw,att.in_proj_bias[:768]).reshape(-1,49,12,64).transpose(1,2)
    k=F.linear(t,kw).reshape(-1,49,12,64).transpose(1,2)
    c=torch.minimum(((q/8)@k.mT).softmax(-1).amin(2),a)
    mass=c.sum(-1,True)
    raw=freeze.pool(val,a,op);z=freeze.pool(val,a-c,op)
    control=freeze.pool(val,a*(1-mass),op)
    err=(raw-z-freeze.pool(val,c,op)).abs().max()/raw.abs().max()
    return F.normalize(torch.stack([raw,z,control],1),dim=-1),mass.squeeze(-1),err

@torch.inference_mode()
def run():
    role='sketch';rows=[];parts=[];err=0.;n=0
    io.setup()
    old, meta = freeze.source(role)
    paths = io.paths()[0 if role=="sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    layer = reader.blocks[-1]
    att = layer.attn
    op = {"out": att.out_proj.weight, "gain": v.ln_post.weight, "proj": v.proj}
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:,None,None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:,None,None]
    for j, b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels", paths),64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        z = v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)
                     + v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:
            z = block(z)
        t = layer.ln_1(z[1:]).transpose(0,1)
        a = F.linear(t, bank).transpose(1,2).softmax(-1)
        val = F.linear(t, att.in_proj_weight.chunk(3)[2]).view(len(t),49,12,64).transpose(1,2)

        out,m,e=read(t,a,val,att,op)
        if n==0:torch.testing.assert_close(read(t[:1],a[:1],val[:1],att,op)[0],out[:1],atol=1e-5,rtol=1e-5)
        err=max(err,e.item(),(out[:,0].cpu()-old['visual'][n:n+len(b)]).abs().max().item())
        parts.append(m.cpu());rows.append(out);n+=len(b)
        if j%64==0:print(n,err,flush=True)
    assert n==14179 and err<1e-5
    X=torch.cat(rows);g=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];res=[];energy=[]
    for a in X.unbind(1):
        m=torch.cat([score.evaluate.batched_metrics((a[l:l+64]@g.T).cpu(),y[l:l+64],gl,0,100) for l in range(0,n,64)])
        res.append(m);print(m.double().mean(0)*100,flush=True)
        Z=torch.stack([a[y.cuda()==i].double().mean(0) for i in range(25)])@g.double().T
        Z=Z-Z.mean(1,True);energy.append(Z@Z.T/len(g))
    np.savez_compressed(io.OUT/'receiver.npz',x=torch.stack(res,1).numpy(),mass=torch.cat(parts).numpy(),energy=torch.stack(energy).cpu().numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,evaluator=io.sha(score.evaluate.__file__))

if __name__=='__main__':run()
