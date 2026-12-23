"""Test consecutive CLS-to-patch-to-CLS dependencies without changing the RGB input."""
from pathlib import Path
from torch.nn import functional as F
from . import role_bindingdepth as bd, role_writebind as wb, native_ties as nt
from .radial import io, torch as t, np


def edges(block,x):
    a = block.attn
    d,h = a.embed_dim,a.num_heads
    qk = F.linear(x,a.in_proj_weight[:2*d],a.in_proj_bias[:2*d])
    q,k = [v.transpose(0,1).reshape(x.size(1),len(x),h,d//h).transpose(1,2)
           for v in qk.chunk(2,dim=-1)]
    att = ((q@k.mT)/(d//h)**.5).softmax(-1)
    return att[:,:,1:,0].mean(1),att[:,:,0,1:].mean(1)


def contact(b,r):
    b,r = b.double(),r.double()
    return t.stack([(b*r).sum(1),b.mean(1)*r.sum(1),b.mean(1),r.sum(1)],1)


def cls(block,c,x):
    out = c + block.attn(x[:1],x,x,need_weights=False)[0]
    return out+block.mlp(block.ln_2(out))


def inspect(reader,z,verify):
    bprev,private = None,None
    stats,errors = [],[]
    v = reader.visual
    for j,layer in enumerate(reader.blocks):
        x = layer.ln_1(z)
        b,r = edges(layer,x)
        nxt = layer(z)
        if j>0:
            alt = t.cat([z[:1],private],0)
            # Same attention implementation for both members of the contrast.
            direct = cls(layer,z[:1],x)
            changed = cls(layer,z[:1],layer.ln_1(alt))
            project = lambda c: F.normalize(v.ln_post(c[0]) @ v.proj,dim=-1)
            base = project(direct)
            err = (base-project(nxt)).abs().amax()
            err2 = (direct-nxt[:1]).abs().amax()
            referr = (project(changed)-project(layer(alt))).abs().amax() if verify else err.new_zeros(())
            errors.append(t.stack([err,err2,referr]))
            change = (base-project(changed)).double().norm(dim=1)
            raw = (direct[0]-changed[0]).double().norm(dim=1)
            stats.append(t.cat([contact(bprev,r),change[:,None],raw[:,None]],1))
        if j+1<len(reader.blocks):
            private = layer(z[1:])
            bprev = b
        z = nxt
    out = F.normalize(v.ln_post(z[0]) @ v.proj,dim=-1)
    return out,t.stack(stats,1),t.stack(errors).max(0).values


def extract(reader,paths,frozen):
    v = reader.visual
    mean,sd = [t.tensor(u,device='cuda')[:,None,None] for u in (io.CLIP_MEAN,io.CLIP_STD)]
    stats,errs = [],[]
    pos = 0
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        im = (rgb.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/sd
        z,_ = bd.pixels(v,im)
        out,b,e = inspect(reader,z,pos==0)
        t.testing.assert_close(out,frozen[pos:pos+len(out)].cuda(),atol=0,rtol=0)
        stats.append(b.cpu())
        errs.append(e)
        pos += len(im)
        if pos%4096==0 or pos==len(paths):
            print(pos,t.stack(errs).amax(0).tolist(),flush=True)
    assert pos==len(paths)
    return t.cat(stats),t.stack(errs).amax(0).cpu()


@t.inference_mode()
def run():
    reader = wb.setup()
    assert not any(p.requires_grad for p in reader.visual.parameters())
    ref,cache = nt.cached()
    (q,eq),(g,eg) = [extract(reader,paths,cache[k]) for k,paths in zip(('q','g'),io.paths())]
    _,lab,src = io.labels()
    a,m = bd.summarize(q,g,lab,src)
    assert a.shape==(3,25,11,6)
    e = t.stack([eq,eg]).numpy()
    print('stats',a[:,:,1:].mean((1,2)),e,flush=True)
    assert e[:,[0,2]].max()<1.e-4
    np.savez_compressed(io.OUT/'role_return.npz',a=a,x=q[:,1:,4].mean(1).numpy(),
                        end=q[:,-1,4].numpy(),means=m,err=e,src=src.numpy(),g=lab.numpy(),
                        ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],ref=io.sha(io.OUT/'native_support.npz'),
                        code=io.sha(__file__),bd=io.sha(bd.__file__),wb=io.sha(wb.__file__),
                        nt=io.sha(nt.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
