"""Verify invariance to independent reindexing of contextual K,V pairs inside each head."""
from pathlib import Path
import copy
from .radial import io, torch as t, np, freeze, normalize
from . import native_ties as nt
from torch.nn import functional as F


def compare(q,k,v,exclude_cls):
    # q B,H,1,D. CLS stays at index zero in the native control.
    start = int(not exclude_cls)
    def logits(keys):
        return ((q@keys.mT)/8).squeeze(2)
    def average(keys,values):
        return (logits(keys).softmax(-1)[:,:,None,:]@values).flatten(1)
    raw=logits(k)
    order=raw[:,:,start:].argsort(dim=-1,descending=True,stable=True)
    i,j=t.triu_indices(q.shape[1],q.shape[1],1,device=q.device)
    same=(order[:,i,0]==order[:,j,0]).double().mean(1)
    if start:
        order=t.cat([t.zeros_like(order[:,:,:1]),1+order],2)
    reorder=lambda z:z.gather(2,order[...,None].expand_as(z))
    kp=reorder(k)
    after=logits(kp)[:,:,start:].argmax(2)
    assert not after.any()
    return average(k,v),average(kp,reorder(v)),same


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(3)
    ref,cache=nt.cached()
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==ref['ck']
    reader=io.visual.VisualReadouts(ck)
    assert not any(p.requires_grad for p in reader.visual.parameters())
    v=reader.visual
    layer=reader.blocks[-1]
    last=copy.deepcopy(layer).double()
    post=copy.deepcopy(v.ln_post).double()
    proj=v.proj.double()
    # LayerNorm in OpenAI CLIP casts to float32. Use explicit float64 layer_norm here.
    def ln(x,l):
        return F.layer_norm(x,l.normalized_shape,l.weight,l.bias,l.eps)
    def finish(x):
        h=x+last.mlp(ln(x,last.ln_2))
        return normalize(ln(h,post)@proj)
    def linear(x):
        return normalize(((x-x.mean(-1,keepdim=True))*post.weight)@proj)
    A=last.attn
    qw,kw,vw=A.in_proj_weight.chunk(3)
    qb,kb,vb=A.in_proj_bias.chunk(3)
    init=v.ln_pre(v.class_embedding+v.positional_embedding[0]).double()
    fixed=F.linear(ln(init,last.ln_1),qw,qb).reshape(1,12,1,64)
    mean,sd=[t.tensor(u,device='cuda')[:,None,None] for u in (io.CLIP_MEAN,io.CLIP_STD)]
    errors=[];stats=[];counts=[]
    for role,paths,key in zip(('sketch','photo'),io.paths(),('q','g')):
        old,_=freeze.source(role)
        pos=0;errs=[];coinc=[]
        for im in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
            sl=slice(pos,pos+len(im))
            x=im.cuda().permute(0,3,1,2).contiguous().float()/255
            z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
            z=v.ln_pre(t.cat([v.class_embedding.expand(len(z),1,-1),z],1)+v.positional_embedding).transpose(0,1)
            for b in reader.blocks[:-1]:
                z=b(z)
            orig=normalize(v.ln_post(layer(z)[0])@v.proj)
            assert t.equal(orig,cache[key][sl].cuda())
            baseline=io.fixed.read(reader,z[1:],io.fixed.filters(reader))
            err=(baseline-old['visual'][sl].cuda()).abs().amax()
            h=ln(z.double(),last.ln_1).transpose(0,1)
            heads=lambda v:v.reshape(len(x),-1,12,64).transpose(1,2)
            q=heads(F.linear(h[:,:1],qw,qb))
            k=heads(F.linear(h,kw,kb))
            val=heads(F.linear(h,vw,vb))
            a,b,c=compare(q,k,val,False)
            m,n=z[0].double()+A.out_proj(a),z[0].double()+A.out_proj(b)
            u,w,d=compare(fixed,k[:,:,1:],heads(F.linear(h[:,1:],vw)),True)
            o,l=F.linear(u,A.out_proj.weight),F.linear(w,A.out_proj.weight)
            diff=lambda a,b:(a-b).abs().amax()
            errs.append(t.stack([err,diff(a,b),diff(m,n),diff(finish(m),finish(n)),
                                 diff(u,w),diff(o,l),diff(linear(o),linear(l)),
                                 diff(finish(m),orig),diff(linear(o),baseline)]))
            coinc.append(t.stack([c,d],1))
            pos+=len(x)
            if pos%4096==0:print(role,pos,flush=True)
        last_err=t.stack(errs).amax(0).cpu().numpy()
        assert pos==len(paths) and last_err[0]<1e-6 and last_err[1:7].max()<1e-9
        errors.append(last_err);stats.append(t.cat(coinc).mean(0).cpu().numpy());counts.append(pos)
        print(role,pos,last_err,stats[-1],flush=True)
    np.savez_compressed(io.OUT/'role_addressproof.npz',errors=errors,stats=stats,n=counts,
                        ck=io.sha(ck),code=io.sha(__file__),gpu=t.cuda.get_device_name(),
                        fixed=io.sha(io.fixed.__file__),ref=io.sha(io.OUT/'native_support.npz'))

if __name__=='__main__':
    run()
