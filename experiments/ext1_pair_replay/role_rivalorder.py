"""Measure strict switches of negative classes on matched, disjoint reference halves."""
from pathlib import Path
from .role_rivalshift import t,np,io,freeze,rd,re,swap,divide,summarize,means
from . import role_rivalshift as rs, native_ties as nt, refine_measure as rm


def preference(scores,qid,ref,cl,splits):
    # The negative-only weighted marginal percentile is invariant to any strictly
    # increasing transformation applied to a query's scores.
    v,k = scores.sort(dim=1,descending=True,stable=True)
    rev = (-v).contiguous()
    first = t.searchsorted(rev,rev,right=False)
    last = t.searchsorted(rev,rev,right=True)-1
    j = ref[k]
    y = cl[j]
    n = len(cl.bincount())
    base = (y!=cl[qid][:,None])*ref.bincount().double().reciprocal()[j]
    out = []
    for include in splits:
        mass = base*include[j]
        cum = mass.cumsum(1)
        before = (cum-mass).gather(1,first)
        through = cum.gather(1,last)
        win = 1-(before+through)/(2*cum[:,-1:])
        row = t.zeros(len(v),n,device=v.device,dtype=t.double)
        row.scatter_add_(1,y,mass*win)
        out.append(row*((n-1)/cum[:,-1:]))
    return t.stack(out)


def panels(s,qid,ref,cl,splits):
    q,r,c,parts = [v.cuda() for v in (qid,ref,cl,splits)]
    out,errs = [],[]
    for j,b in enumerate(s.split(64)):
        ids = q[j*64:j*64+len(b)]
        scores = b.cuda()
        v,e = rs.losses(scores,ids,r,c,parts)
        a = preference(scores,ids,r,c,parts)
        out.append(t.stack((v,a)))
        errs.append(t.stack([e,(a.sum(2)-(v.shape[2]-1)/2).abs().amax()]))
    e = t.stack(errs).amax(0).cpu()
    assert e.max()<1.e-8
    return t.cat(out,2).cpu(),e


def flip(s,p,cl,eps=1.e-12):
    n = s.shape[-1]
    i,j = t.triu_indices(n,n,1)
    mask = (i!=cl[:,None]) & (j!=cl[:,None])
    def order(x):
        z = x[:,i]-x[:,j]
        return t.where(z.abs()>eps,z.sign(),0.)
    a,b = order(s),order(p)
    return b*(a*b<0)*mask


def diagnostic(s,p,inv,cl):
    n = len(cl.bincount())
    count = (n-1)*(n-2)/2
    unit = lambda x: x/t.where(x.norm(dim=1,keepdim=True)>0,x.norm(dim=1,keepdim=True),1.)
    rows = []
    for j in range(4):
        u,v = s[0,j],p[0,j]
        rows.append([flip(u,v,cl[inv]),flip(s[1,j],p[1,j],cl[inv]),unit(v)-unit(u)])
    result = []
    for i in [0,2]:
        row = []
        for a,b in zip(rows[i],rows[i+1]):
            avg = lambda x: means(means(x[None],inv,len(cl)),cl,n)[0].sum(1)
            rate = avg((a.abs()+b.abs())/2)
            same = avg((a*b).clamp_min(0))
            opposite = avg((-a*b).clamp_min(0))
            base = summarize(a[None],b[None],inv,cl)[0]
            ext = t.stack([rate,same,opposite],1)
            row.append(t.cat([base,ext],1)/(count if a.size(1)!=n else 1))
        result.append(t.stack(row))
    z = t.stack(result)
    assert t.isfinite(z).all()
    assert (z[...,0]-z[...,5]+z[...,6]).abs().max()<1.e-10
    return z


def extract(mode):
    if mode in ('R','fixed'):
        q,g = [freeze.cached(k) for k in ('sketch','photo')]
        ij = t.triu_indices(512,512,device='cuda')
        scale = (1+(ij[0]!=ij[1]).double()).sqrt()
        size = len(scale) if mode=='R' else 512
        bank = t.empty(17100,size,device='cuda')
        for l,z in swap.features(g,mode,ij,scale):
            bank[l:l+len(z)] = z
        assert l+len(z)==17100
        print(mode,'gallery',flush=True)
        Q = t.empty(14179,size)
        raw = t.empty(14179,17100)
        for l,z in swap.features(q,mode,ij,scale):
            sl = slice(l,l+len(z))
            Q[sl] = z.cpu()
            raw[sl] = (z@bank.T).cpu()
        assert l+len(z)==14179
        Q = Q.cuda() if size==512 else bank[:len(Q)].copy_(Q)
        keys = [q[-1]['sha256'],g[-1]['sha256']]
    else:
        f,c = nt.cached()
        Q,G = c['q'].cuda(),c['g'].cuda()
        if mode=='z':
            T,mu = rm.bank(c)
            Q,G = rm.embed(Q,T[0],mu,False),rm.embed(G,T[1],mu,False)
        else:
            assert mode=='CLS'
        raw = t.cat([(z@G.T).cpu() for z in Q.split(64)])
        keys = [str(f['cache']),str(f['code'])]
        del G
    assert raw.shape==(14179,17100) and raw.isfinite().all()
    print(mode,'cross',flush=True)
    return swap.self_scores(Q),raw,keys


@t.inference_mode()
def run(path=__file__,mode='R'):
    io.setup()
    t.set_num_threads(2)
    ss,raw,keys = extract(mode)
    _,lab,src = io.labels()
    ids,inv = src.unique(return_inverse=True)
    cl = lab[ids]
    assert len(ids)==2500 and cl.bincount().eq(100).all() and len(cl.bincount())==25
    sp = raw[:,ids]
    del raw
    split = [divide(cl,i) for i in (42,43)]
    parts = t.stack([split[0],1-split[0],split[1],1-split[1]])
    p,ep = panels(sp,inv,t.arange(len(ids)),cl,parts)
    s,es = panels(ss,inv,inv,cl,parts)
    stats = diagnostic(s,p,inv,cl)
    z = t.stack([means(means(v[0],inv,len(ids)),cl,25) for v in (s,p)])
    empty = t.stack([(v[0].sum(2)==0).sum(1) for v in (s,p)])
    print('strict',stats[:,0].mean(1).tolist(),empty.tolist(),flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),mode=mode,stats=stats.numpy(),
                        panel=z.numpy(),empty=empty.numpy(),seed=[42,43],splits=parts.numpy(),
                        src=src.numpy(),g=lab.numpy(),err=t.stack([es,ep]).numpy(),keys=keys,
                        code=io.sha(path),body=io.sha(__file__),rs=io.sha(rs.__file__),
                        swap=io.sha(swap.__file__),re=io.sha(re.__file__),rad=io.sha(rd.__file__),
                        fs=io.sha(freeze.__file__),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
                        ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
