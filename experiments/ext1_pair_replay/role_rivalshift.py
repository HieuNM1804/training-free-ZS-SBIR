"""Diagnose transfer of errors across two independent sets of source identities."""
from pathlib import Path
from .role_domainswap import t, np, io, freeze, rd, re
from . import role_domainswap as swap


def divide(cl,seed):
    gen = t.Generator().manual_seed(seed)
    panel = t.zeros_like(cl)
    for c in range(cl.max().item()+1):
        idx = t.where(cl==c)[0]
        assert len(idx)%2==0
        panel[idx[t.randperm(len(idx),generator=gen)[:len(idx)//2]]] = 1
    return panel


def losses(scores,query,ref,cl,splits):
    """Distribute weighted 1-A exactly over rival labels, including tied thresholds."""
    v,k = scores.sort(dim=1,descending=True,stable=True)
    rev = (-v).contiguous()
    left = t.searchsorted(rev,rev,right=False)
    right = t.searchsorted(rev,rev,right=True)-1
    j = ref[k]
    y = cl[j]
    same = y==cl[query][:,None]
    base = (j!=query[:,None])*ref.bincount().double().reciprocal()[j]
    outputs,errors = [],[]
    for include in splits:
        mass = base*include[j]
        pos = mass*same
        denom = mass.cumsum(1).gather(1,right)
        denom = t.where(denom>0,denom,1.)
        w = pos/pos.sum(1,keepdim=True)
        tails = (w/denom).flip(1).cumsum(1).flip(1)
        loss = (mass-pos)*tails.gather(1,left)
        row = t.zeros(len(scores),len(cl.bincount()),device=v.device,dtype=t.double)
        row.scatter_add_(1,y,loss)
        a = (w*pos.cumsum(1).gather(1,right)/denom).sum(1)
        errors.append((a+row.sum(1)-1).abs().amax())
        outputs.append(row)
    return t.stack(outputs),t.stack(errors).max()


def profile(s,qid,ref,cl,splits):
    q,r,c,parts = [v.cuda() for v in (qid,ref,cl,splits)]
    out,err = [],[]
    for j,b in enumerate(s.split(64)):
        v,e = losses(b.cuda(),q[j*64:j*64+len(b)],r,c,parts)
        out.append(v)
        err.append(e)
    x = t.cat(out,1)
    e = t.stack(err).max().item()
    assert e<1.e-8 and x.isfinite().all()
    return x.cpu(),e


def means(x,index,n):
    y = t.zeros(len(x),n,x.size(2),dtype=x.dtype).index_add_(1,index,x)
    return y/index.bincount()[None,:,None]


def summarize(a,b,inv,cl):
    # Cross products for drawings, sources and classes. Keep separate query classes.
    n = len(cl.bincount())
    x,y = means(a,inv,len(cl)),means(b,inv,len(cl))
    u,v = means(x,cl,n),means(y,cl,n)
    point = means(means(a*b,inv,len(cl)),cl,n).sum(2)
    origin = means(x*y,cl,n).sum(2)
    group = (u*v).sum(2)
    count = cl.bincount().double()
    other = (count*group-origin)/(count-1)
    return t.stack([point,origin,group,other],2)


def decompose(s,p,inv,cl):
    mask = cl[inv][:,None]!=t.arange(s.size(2))
    def center(d):
        return d-mask*(d.sum(2,keepdim=True)/mask.sum(1)[:,None])
    z = t.stack((center(p-s),p-s,center(s),center(p),center(p+s)),1)
    assert z.shape[:2]==(5,5)
    return t.stack([summarize(z[i],z[i+1],inv,cl) for i in [1,3]]),z[0]


@t.inference_mode()
def run(path=__file__,mode='R'):
    io.setup()
    t.set_num_threads(2)
    q,g = [freeze.cached(k) for k in ('sketch','photo')]
    ij = t.triu_indices(512,512,device='cuda')
    scale = (1+(ij[0]!=ij[1]).double()).sqrt()
    dim = len(scale) if mode=='R' else 512
    bank = t.empty(17100,dim,device='cuda')
    for l,z in swap.features(g,mode,ij,scale):
        bank[l:l+len(z)] = z
    assert l+len(z)==17100
    print(mode,'gallery',flush=True)
    Q = t.empty(14179,dim)
    all_scores = t.empty(14179,17100)
    for l,z in swap.features(q,mode,ij,scale):
        sl = slice(l,l+len(z))
        Q[sl] = z.cpu()
        all_scores[sl] = (z@bank.T).cpu()
    assert l+len(z)==14179 and all_scores.isfinite().all()
    _,lab,src = io.labels()
    ids,inv = src.unique(return_inverse=True)
    cl = lab[ids]
    assert len(ids)==2500 and len(cl.bincount())==25 and cl.bincount().eq(100).all()
    sp = all_scores[:,ids]
    del all_scores
    bank = bank[:len(Q)]
    bank.copy_(Q)
    del Q
    print(mode,'cross',flush=True)
    ss = swap.self_scores(bank)
    del bank
    split = [divide(cl,i) for i in (42,43)]
    splits = t.stack([t.ones_like(cl),split[0],1-split[0],split[1],1-split[1]])
    p,ep = profile(sp,inv,t.arange(len(ids)),cl,splits)
    s,es = profile(ss,inv,inv,cl,splits)
    stats,full = decompose(s,p,inv,cl)
    a = 1-t.stack([s[0],p[0]]).sum(2)
    panel = t.stack([means(means(u,inv,len(ids)),cl,25) for u in [s,p]])
    print('A, errors',a.mean(1).tolist(),es,ep,flush=True)
    print('K T C C-other',stats[:,0].mean(1).tolist(),flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),mode=mode,stats=stats.numpy(),a=a.numpy(),
                        single=summarize(full,full,inv,cl).numpy(),panel=panel.numpy(),
                        seed=[42,43],splits=splits.numpy(),src=src.numpy(),g=lab.numpy(),err=[es,ep],
                        code=io.sha(path),body=io.sha(__file__),swap=io.sha(swap.__file__),
                        re=io.sha(re.__file__),rad=io.sha(rd.__file__),fs=io.sha(freeze.__file__),
                        sk=q[-1]['sha256'],ph=g[-1]['sha256'],ck=io.visual.CHECKPOINT_SHA,
                        gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
