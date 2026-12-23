"""Separate the information sent by CLS and the contraction of patch messages."""
from pathlib import Path
from torch.nn import functional as F
from .role_return import t, np, io, wb, nt
from . import refine_measure as rm, role_energyclamp as ec


def parts(b,c,u):
    w = b.square()
    total = w.sum(2,keepdim=True)
    mean = (w*u).sum(2,keepdim=True)/t.where(total>0,total,1.)
    return b*(c-mean),b*(mean-u)


def inspect(z,block,last,v):
    # Capture the actual input of the original MLP. Keep the CLS row unmodified.
    seen = []
    handle = block.ln_2.register_forward_pre_hook(lambda layer,x:seen.append(x[0]))
    try:
        orig = block(z)
    finally:
        handle.remove()
    assert len(seen)==1
    pre = seen[0]
    a = block.attn
    qkv = F.linear(block.ln_1(z),a.in_proj_weight,a.in_proj_bias)
    q,k,val = [x.transpose(0,1).reshape(z.size(1),50,12,64).transpose(1,2).double()
               for x in qkv.chunk(3,dim=-1)]
    logits = (q[:,:,1:]@k.mT)/8
    probs = logits.softmax(-1)
    b = probs[...,:1]
    u = logits[...,1:].softmax(-1)@val[:,:,1:]
    B,L = parts(b,val[:,:,:1],u)
    def proj(x):
        return F.linear(x.transpose(1,2).flatten(2),a.out_proj.weight.double()).transpose(0,1)
    def read(x):
        return F.normalize(v.ln_post(last(x)[0])@v.proj,dim=-1)
    def remove(x):
        h = pre.clone()
        h[1:] -= proj(x).float()
        state = h+block.mlp(block.ln_2(h))
        assert t.equal(state[0],orig[0])
        return read(state)
    no = read(t.cat([orig[:1],block(z[1:])]))
    actual = read(orig)
    ctrl = remove(B+L)
    out = t.stack([no,remove(L),remove(B),actual])
    err = t.stack([(probs@val-u-B-L).abs().max(),(B*L).sum((2,3)).abs().max(),
                   (b*L).sum(2).abs().max(),(no-ctrl).abs().max(),
                   (out.norm(dim=2)-1).abs().max()])
    norm = lambda x: x.square().sum((1,2,3))
    sb,sl = norm(B),norm(L)
    rho = sb/(sb+sl)
    distance = (out[:3]-actual[None]).double().norm(dim=2).T
    trace = t.cat([rho[:,None],distance],1)
    return out,err,trace


def capture(reader,paths,cache):
    layer,last = reader.blocks[-2:]
    start,rows,errs,trace = 0,[],[],[]
    for z in wb.image_states(reader,paths):
        out,e,q = inspect(z,layer,last,reader.visual)
        n = len(q)
        assert t.equal(out[-1],cache[start:start+n].cuda())
        start += n
        rows.append(out.cpu())
        errs.append(e)
        trace.append(q.cpu())
        if start%4096==0 or start==len(paths):
            print(start,t.stack(errs).amax(0).tolist(),flush=True)
    e = t.stack(errs).amax(0).cpu().numpy()
    tr = t.cat(trace)
    assert start==len(paths) and np.all(e < [1.e-10,1.e-8,1.e-9,1.e-4,1.e-5]),e
    assert tr.isfinite().all() and (tr[:,0]<=1).all() and (tr>=0).all()
    return t.cat(rows,1),tr.numpy(),e


@t.inference_mode()
def run(path=__file__,role='sketch'):
    reader = wb.setup()
    ref,cache = nt.cached()
    assert not any(w.requires_grad or w.grad is not None for w in reader.visual.parameters())
    index = ['sketch','photo'].index(role)
    fixed = cache['g' if index==0 else 'q'].cuda()
    varied = cache['q' if index==0 else 'g']
    feats,trace,errs = capture(reader,io.paths()[index],varied)
    T,mu = rm.bank(cache)
    other = rm.embed(fixed,T[1-index],mu,False)
    rows,ev = [],[]
    for tag,x in zip(['none','B','L','both'],feats):
        reading = rm.embed(x.cuda(),T[index],mu,False)
        Q,G = (reading,other) if index==0 else (other,reading)
        batch = ((l,(Q[l:l+64]@G.T).cpu()) for l in range(0,len(Q),64))
        a,err = ec.assess(batch)
        print(role,tag,a.mean(0).tolist(),err,flush=True)
        rows.append(a)
        ev.append(err)
        del Q,G,reading
    _,lab,src = io.labels()
    y = lab[src]
    sums = np.stack([np.stack([row[y.numpy()==j].astype('float64').sum(0) for j in range(25)]) for row in rows])
    counts = t.zeros((4,25),dtype=t.long)
    for k,row in enumerate(rows):
        counts[k] = y[t.from_numpy(row[:,2]==0)].bincount(minlength=25)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,ap=np.stack(rows)[:,:,0].astype('float32'),
                        trace=trace.astype('float32'),errs=errs,role=role,err=ev,empty=counts.numpy(),
                        src=src.numpy(),g=lab.numpy(),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
                        ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(path),body=io.sha(__file__),
                        rm=io.sha(rm.__file__),ec=io.sha(ec.__file__),nt=io.sha(nt.__file__),
                        wb=io.sha(wb.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
