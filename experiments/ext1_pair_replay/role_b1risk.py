"""Charge every official full-gallery inversion, with disjoint diagnostic witnesses."""
from pathlib import Path
from .role_b1inverse import t,np,io,metric,nt,pv
from . import role_b1inverse as inv,role_b1paired as paired


def split(y,s,seed=42):
    gen = t.Generator().manual_seed(seed)
    source = s.unique()
    result = t.full_like(y,-1)
    for c in range(25):
        k = source[y[source]==c]
        assert len(k)==100
        result[k[t.randperm(100,generator=gen)]] = t.arange(100)%4
    return result


def ordering(X,Y,y,s):
    rows,checks,ap = [],[],[]
    for j,x in enumerate(X.split(64)):
        a = (x@Y.T).cpu()
        v = ((a+1)*.5).clamp(min=t.finfo(a.dtype).eps,max=1.)
        o = v.topk(len(y),dim=1,sorted=True).indices
        rows.append(o.short())
        cls = y[s[j*64:j*64+len(a)]]
        ref = metric.metrics.evaluate_batch([(a[-1],cls[-1])],y,0,100)
        actual = metric.evaluate.batched_metrics(a,cls,y,0,100)
        checks.append(float(abs(ref[0,0]-actual[-1,0])))
        ap.append(actual[:,0])
    assert max(checks)<1.e-6 and len(y)<32768
    return t.cat(rows),t.cat(ap),max(checks)


def prepare(order,c,y):
    pos,neg = t.where(y==c)[0],t.where(y!=c)[0]
    rank = t.empty_like(order).scatter_(1,order,t.arange(len(y),device=y.device).expand_as(order))
    rp,ip = rank[:,pos].sort(1)
    before = (y[order]==c).cumsum(1).gather(1,rank[:,neg])
    charge = (1./len(pos))/(rp.double()+1)
    return pos[ip],neg,before,charge


def assign(prepared,c,y,fold,qf,anchor,pref):
    # The query fold and unpaired gallery entries impose no extra restriction.
    pos,neg,before,charge = prepared
    n,P = pos.shape
    C = pref.shape[1]
    D = 2*C
    negclass = y[neg]
    nwin = (pref[neg,negclass]>pref[neg,c]).long()
    cell = D*before+2*negclass+nwin
    pwin = pref[pos,c][:,:,None]>pref[pos]
    out = charge.new_zeros(n,C,2,2)
    nf = fold[neg]
    pf = fold[pos]
    for extra in range(4):
        if extra==anchor:
            continue
        if extra==qf:
            pmask = (pf==qf)|(pf==-1)
        else:
            pmask = pf==extra
        other = (nf!=-1)&(nf!=qf)&(nf!=extra)
        # Number of panels not used by any one of the three source IDs.
        eligible = 3-int(extra!=qf)-other.long()
        nw = (nf!=anchor).double()/eligible
        # Bucket negatives by the number of positives before them. At positive k
        # all buckets 0..k contribute. The last bucket contains only unused tails.
        hist = charge.new_zeros(n,(P+1)*D).scatter_add_(1,cell,nw.expand_as(cell))
        counts = hist.view(n,P+1,C,2)[:,:-1].cumsum(1)
        cost = counts*(pmask*charge)[:,:,None,None]
        yes = (cost*pwin[:,:,:,None]).sum(1)
        out[:,:,1] += yes
        out[:,:,0] += cost.sum(1)-yes
    return out


def contrast(logit,s,g,fold,anchor,word,c):
    # Rows from competing class d, with equal weight per source, yield P(m_q > m_d).
    z = logit[:,word]
    m = z[:,[c]]-z
    t0 = s.bincount()
    pct = t.zeros_like(m)
    for d in range(len(word)):
        if c==d:
            continue
        use = (g[s]==d)&(fold[s]!=anchor)
        v,idx = m[use,d].sort()
        w = 1./t0[s[use]][idx].double()
        target = m[:,d].contiguous()
        left = t.searchsorted(v,target,right=False)
        right = t.searchsorted(v,target,right=True)
        cdf = t.nn.functional.pad(w.cumsum(0),(1,0))/w.sum()
        pct[:,d] = (cdf[left]+cdf[right])/2
    return m>0,pct


@t.inference_mode()
def run(path=__file__,kind=0):
    io.setup()
    t.set_num_threads(2)
    ref,cache = nt.cached()
    q,g = cache['q'].cuda(),cache['g'].cuda()
    D,F = cache['W'].cuda()
    if kind==0:
        model = pv.rebuild(D,F)
        X,Y = pv.query(model,q,601,30.),g
        L = inv.source(model,q)
        R = g.double()@model.output_atoms.T
    else:
        L = (100*(q@D.T)).double()
        X = L.float().softmax(1)
        Y = (100*(g@F.T)).softmax(1)
        R = Y.double()
    # Labels enter only for measurement. The original two independent descriptors
    # are fixed, and none of the following quantities are used to rank the gallery.
    _,y,s = io.labels()
    orders,ap,err = ordering(X,Y,y,s)
    print('official',ap.double().mean(),err,flush=True)
    fold = split(y,s)
    y,s,fold = [x.cuda() for x in (y,s,fold)]
    words = []
    for f in range(4):
        use = fold==f
        assert int(use.sum())==625
        table = paired.name_ap(R[use],y[use],R.new_ones(625))
        words.append(table.argmax(1))
    totals = t.zeros(25,25,2,2,2,device=g.device,dtype=t.double)
    auc = t.zeros(25,25,2,device=g.device,dtype=t.double)
    free = t.zeros(25,25,2,device=g.device,dtype=t.double)
    overlaps = t.zeros(25,25,device=g.device,dtype=t.double)
    cost = t.zeros(len(q),device=g.device,dtype=t.double)
    for c in range(25):
        witness = []
        for f,word in enumerate(words):
            win,rate = contrast(L,s,y,fold,f,word,c)
            witness.append((R[:,word],win,rate,word==word[c]))
        for qf in range(4):
            ix = t.where((y[s]==c)&(fold[s]==qf))[0]
            for ids in ix.split(32):
                order = orders[ids.cpu()].cuda().long()
                prepared = prepare(order,c,y)
                for f,(pref,win,rate,same) in enumerate(witness):
                    if qf==f:
                        continue
                    w = assign(prepared,c,y,fold,qf,f,pref)
                    mask = win[ids]
                    fees = w.sum((2,3))
                    overlaps[c] += fees.sum(0)*same
                    cost[ids] += fees.sum(1)
                    free[c,:,0] += mask.double().sum(0)/3
                    free[c,:,1] += rate[ids].sum(0)/3
                    for positive in (0,1):
                        u = (mask==positive)
                        totals[c,:,positive] += (w*u[:,:,None,None]).sum(0)
                        auc[c,:,positive] += (fees*u*rate[ids]).sum(0)
        if c%5==4:
            use = y[s]<=c
            ce = (cost[use].cpu()+ap[use.cpu()].double()-1).abs().max()
            print(c,float(ce),flush=True)
            assert ce<1.e-6
    assert totals.min()>-1.e-8 and totals.diagonal().abs().max()<1.e-8
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),kind=kind,totals=totals.cpu().numpy(),
        auc=auc.cpu().numpy(),free=free.cpu().numpy(),collision=overlaps.cpu().numpy(),
        err=err,ap=ap.numpy(),cost=cost.cpu().numpy(),fold=fold.cpu().numpy(),
        g=y.cpu().numpy(),src=s.cpu().numpy(),code=io.sha(path),body=io.sha(__file__),
        source=io.sha(paired.__file__),pv=io.sha(pv.__file__),nt=io.sha(nt.__file__),
        inv=io.sha(inv.__file__),cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,
        evaluator=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),
        gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
