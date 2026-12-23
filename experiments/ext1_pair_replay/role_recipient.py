"""Frozen-path last block contrast. Captures are native outputs without edits."""
from pathlib import Path
from .radial import io,torch as t,np,normalize,metric
from . import native_ties as nt


def extract(ck,paths,reference):
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    assert len(reader.blocks)==12 and not any(p.requires_grad for p in v.parameters())
    mean,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    rows=[];mid=[];stats=[];err=0.
    hooks=[b.ln_2.register_forward_pre_hook(lambda mod,args:mid.append(args[0])) for b in reader.blocks]
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(t.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        writes=[]
        for block in reader.blocks:
            f=block(z);assert len(mid)==1;h=mid.pop()
            for w in (h-z,f-h):
                writes.append(t.stack([w[0],w[1:].mean(0)]))
            z=f
        def read(a):return normalize(v.ln_post(a)@v.proj,dim=1)
        out=[read(f[0])]
        for u,a in writes[-2:]:
            out.extend([read(f[0]-a),read(f[0]-(u-a)),read(f[0]-u)])
        err=max(err,float((out[-1]-read(h[0])).abs().max()));rows.append(t.stack(out))
        H=t.stack(writes);U=((H-H.mean(-1,keepdim=True))*v.ln_post.weight)@v.proj
        C,P=normalize(U,dim=-1).double().unbind(1)
        stats.append(t.cat([C.sum(1),P.sum(1),(C*P).sum((1,2))[:,None]],1))
    for hook in hooks:hook.remove()
    R=t.cat(rows,1);assert t.equal(R[0],reference.cuda()) and err<1e-5
    n=len(paths);C,P,V=t.stack(stats).sum(0).split([512,512,1],1);V=V[:,0]
    effects=t.stack([V/n,((C*P).sum(1)-V)/(n*(n-1))],1)
    print('exact',n,err,effects[-2:].tolist(),flush=True)
    return R,effects.cpu().numpy(),err

@t.inference_mode()
def run():
    from . import role_secant as se
    io.setup();t.set_num_threads(3);r,c=nt.cached()
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths();assert (len(q),len(p))==(14179,17100)
    Q,o,e=extract(ck,q,c['q']);G,u,h=extract(ck,p,c['g'])
    rows=[];early=[];err=0.
    _,g,s=io.labels();y=g[s]
    for i,(x,w) in enumerate(zip(Q,G)):
        scores=t.cat([(b@w.T).cpu() for b in x.split(64)])
        assert scores.isfinite().all();rows.append(se.assess(scores,str(i)))
        values=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);v=scores[sl];a=metric.evaluate.batched_metrics(v,y[sl],g,200,200)
            b=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],g,200,200)
            err=max(err,float((a[-1]-b[0]).abs().max()));assert err<1e-6
            values.append(a)
        H=t.cat(values).double();early.append(t.stack([H[y==k].sum(0) for k in range(25)]).numpy())
    np.savez_compressed(io.OUT/'role_recipient.npz',a=rows,early=early,orientation=[o,u],errors=[e,h,err],code=io.sha(__file__),se=io.sha(se.__file__),gpu=t.cuda.get_device_name(),ck=io.sha(ck),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
