"""Only endpoint ranks. Attribute precision changes to same- and different-name support."""
from pathlib import Path
from .role_moments import t,np,io,nt,rm,metric
from . import role_moments as mm


def score(x):
    return ((x+1.)*.5).clamp(min=t.finfo(x.dtype).eps,max=1.)


def charges(orders,ok):
    m = ok.sum()
    j = np.arange(1,m+1,dtype=float)
    ranks,nums,aps = [],[],[]
    for order in orders:
        hits = ok[order]
        r = np.flatnonzero(hits)+1
        count = np.empty(len(ok),int)
        count[order] = hits.cumsum()
        nums.append(count)
        ranks.append(r)
        aps.append(np.mean(j/r))
    w = j/(m*ranks[0]*ranks[1])
    pre = np.r_[0.,w.cumsum()]
    delta = pre[nums[0]]-pre[nums[1]]
    delta[ok] = 0
    return delta,np.asarray(aps)


def near(ids,z):
    # ids contains each label's rows sorted by full-precision stored z score.
    d = np.diff(np.log(z[ids]))
    return np.where(np.r_[np.inf,d]<=np.r_[d,np.inf],np.roll(ids,1),np.roll(ids,-1))


def row(orders,z,h,diag,rising,groups,ok):
    delta,ap = charges(orders,ok)
    pos = np.maximum(delta,0)
    neg = np.maximum(-delta,0)
    off = (h>2*diag)
    other = off.copy()
    for idx in groups:
        if not ok[idx[0]]:
            ids = idx[np.argsort(z[idx],kind='stable')]
            other[ids] = off[near(ids,z)]
    lead = np.stack([np.ones_like(ok),rising,off,rising&off,h<0])
    data = np.stack([lead@pos,lead@neg],1)
    check = abs(data[0,0]-data[0,1]-ap[0]+ap[1])
    match = np.array([pos[off].sum(),pos[other].sum()])
    freq = np.concatenate([lead[1:,sl].mean(1) for sl in (ok,~ok)])
    return np.concatenate([ap,data.ravel(),match,freq]),check


@t.inference_mode()
def run(path=__file__,control=False):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    E,mu = rm.bank(c)
    pri = mu.double()
    pri /= pri.sum()
    perm = np.arange(len(pri))
    if control:
        rng = np.random.default_rng(42)
        for part in (perm[:601],perm[601:]):
            rng.shuffle(part)
    basis = mm.geometry(E.double(),pri,t.from_numpy(perm).cuda())[0]
    leverage = basis.square().sum(1).float()
    assert leverage.min()>=0 and leverage.max()<=1 and abs(leverage.double().sum()-1025)<1.e-4
    G = rm.embed(c['g'].cuda(),E[1],mu,False)
    Q = rm.embed(c['q'].cuda(),E[0],mu,False)
    def compact(v):
        return t.cat([(x.double()@basis).float() for x in v.split(512)])
    A,B = compact(Q),compact(G)
    print('code',control,leverage.min().item(),leverage.max().item(),flush=True)
    _,labels,src = io.labels()
    g = labels.numpy()
    y = g[src.numpy()]
    groups = [np.flatnonzero(g==i) for i in range(25)]
    assert min(map(len,groups))>=2 and len(Q)==14179 and len(G)==17100
    rows,errs,ev = [],[],[]
    for j,q in enumerate(Q.split(64)):
        l = j*64
        z,h = q@G.T,A[l:l+len(q)]@B.T
        diag = (q*leverage)@G.T
        errs.append(t.stack([(diag-z).clamp_min(0).amax(),(-diag).clamp_min(0).amax(),
                             (z<=0).double().sum()]))
        z,h,diag = z.cpu(),h.cpu(),diag.cpu()
        trans = [score(v) for v in [z,h]]
        orders = [v.topk(len(g),dim=1,sorted=True).indices.numpy() for v in trans]
        up = (trans[1]>trans[0]).numpy()
        zv,hv,dv = [v.double().numpy() for v in (z,h,diag)]
        for b in range(len(q)):
            ok = g==y[l+b]
            val,e = row([o[b] for o in orders],zv[b],hv[b],dv[b],up[b],groups,ok)
            assert e<1.e-10 and np.isfinite(val).all()
            rows.append(val)
        ev.append([abs(float(metric.metrics.evaluate_batch([(v[-1],labels[src[l+len(q)-1]])],
                                                           labels,0,100)[0,0])-rows[-1][i])
                   for i,v in enumerate([z,h])])
        if l%4096==0:
            print('query',l,flush=True)
    e = t.stack(errs).max(0).values.cpu().numpy()
    assert np.max(ev)<1.e-6 and e[2]==0 and e[:2].max()<1.e-6
    results = np.stack(rows)
    sums = np.stack([results[y==j].sum(0) for j in range(25)])
    print('mean',results.mean(0),e,np.max(ev),flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,n=np.bincount(y),
                        check=e,ev=np.max(ev),control=control,code=io.sha(path),body=io.sha(__file__),
                        mm=io.sha(mm.__file__),rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),
                        ref=io.sha(io.OUT/'native_support.npz'),ck=io.visual.CHECKPOINT_SHA,
                        gpu=t.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()
