"""Replay rejected MVP with exact AP accounting. Ext-1 only."""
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
    from experiments.ext1_visual_error_audit.mvp import score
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
        paper=(old['edge'][sl].cuda()==0).float()[:,None,:]
        paper=paper/paper.sum(2,keepdim=True).clamp_min(1)
        d=torch.zeros_like(end)
        for idx in (20,22):
            layer=reader.blocks[idx//2-1];mlp=layer.mlp
            t=mlp.c_fc(layer.ln_2(states[idx-1]));g=torch.sigmoid(1.702*t)
            change=(paper@(t*g))-t*(paper@g)-g*(paper@t)
            if j==0:
                select=torch.where(paper[0,0]>0)[0]
                if len(select):
                    direct=((t[0,:1]-t[0,select])*(g[0,:1]-g[0,select])).mean(0)
                    torch.testing.assert_close((t*g+change)[0,0],direct,atol=1e-4,rtol=1e-5)
            d+=F.linear(change,mlp.c_proj.weight)
        def pool(x):return freeze.pool(F.linear(x,proj).view(len(x),49,12,64).transpose(1,2),old['attention'][sl].cuda(),op)
        raw=pool(ln(end));err=max(err,float((F.normalize(raw)-old['visual'][sl].cuda()).abs().max()))
        rows.append(torch.stack([raw,pool(ln(end)+(d-d.mean(2,keepdim=True))*gain)]))
        if j%64==0:print('sketch',j,err,flush=True)
    assert err<1e-5 and all(not param.requires_grad for param in v.parameters())
    g=freeze.source('photo')[0]['visual'].cuda();r=torch.cat(rows,1);q=F.normalize(r[1]);assert torch.isfinite(q).all()
    names,gl,src=io.labels();y=gl[src];gallery=gl.numpy();groups=[];initial=[];movement=[];aps=[]
    base=old['visual'].cuda()
    for l in range(0,len(q),64):
        sl=slice(l,l+64);order=[]
        for vec in (base,q):
            sims=(vec[sl]@g.T).cpu()
            scores=((sims+1)*.5).clamp(min=torch.finfo(sims.dtype).eps,max=1.)
            order.append(scores.topk(len(g),dim=1,sorted=True).indices.numpy())
        for t,(a,b) in enumerate(zip(*order)):
            cls=int(y[l+t]);ia=gallery[a]==cls;ib=gallery[b]==cls
            ra=np.flatnonzero(ia)+1;rb=np.flatnonzero(ib)+1;n=len(ra)
            j=np.arange(1,n+1);pa=j/ra;pb=j/rb;aps.append([pa.mean(),pb.mean()])
            lookup=np.empty(len(g),int);lookup[b[ib]]=np.arange(n);other=lookup[a[ia]]
            ids=4*(j-1)//n
            initial.append(np.bincount(ids,weights=pb[other]-pa,minlength=4)/n)
            movement.append(np.bincount(ids,weights=(rb[other]-ra).astype(float),minlength=4)/np.bincount(ids,minlength=4))
            # A negative with h positives before it delays every positive j>h.
            w=j/(ra*rb*n);prefix=np.concatenate(([0.],w.cumsum()))
            pair=[]
            for o,hit in ((a,ia),(b,ib)):
                u=np.flatnonzero(~hit);h=u-np.arange(len(u));labels=gallery[o[u]]
                bins=[]
                for k in range(4):
                    lo,hi=np.searchsorted(ids,[k,k+1]);cost=prefix[hi]-prefix[h.clip(lo,hi)]
                    bins.append(np.bincount(labels,weights=cost,minlength=25))
                pair.append(np.array(bins))
            groups.append(pair[0]-pair[1])
        if l%2048==0:print('replay',l,flush=True)
    groups=np.asarray(groups);initial=np.asarray(initial);aps=np.asarray(aps)
    for z in (groups.sum((1,2)),initial.sum(1)):np.testing.assert_allclose(z,aps[:,1]-aps[:,0],atol=1e-9)
    print('AP',aps.mean(0),flush=True)
    np.savez_compressed(io.OUT/'jrank.npz',groups=groups.astype('f'),initial=initial,move=movement,aps=aps,y=y.numpy(),names=names,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'jeffreys.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
