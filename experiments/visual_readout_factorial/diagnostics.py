"""P86 evaluator only. Order changes are KD; strict comparisons are separate."""
import numpy as np
MODES=('CLIP', 'FP', 'Qproj', 'P01', 'Psham', 'RFP', 'UFP', 'RBias', 'UBias', 'RCLS', 'UCLS', 'RCLSBias', 'UCLSBias', 'RMLP', 'UMLP', 'RBiasMLP', 'UBiasMLP', 'RCLSMLP', 'UCLSMLP', 'RRoute', 'URoute', 'RFPonRoute', 'UFPonRoute', 'RRouteonRoute', 'URouteonRoute', 'Best201')
BASE=0
ANCHORS=(0,)*len(MODES)
PAIRS=[(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0), (19, 0), (20, 0), (21, 0), (22, 0), (23, 0), (24, 0), (25, 0), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 1), (12, 1), (13, 1), (14, 1), (15, 1), (16, 1), (17, 1), (18, 1), (19, 1), (20, 1), (21, 1), (22, 1), (23, 1), (24, 1), (25, 1), (5, 4), (6, 4), (19, 4), (20, 4), (23, 4), (24, 4), (25, 4), (6, 5), (8, 7), (10, 9), (12, 11), (14, 13), (16, 15), (18, 17), (20, 19), (22, 21), (24, 23), (7, 5), (8, 6), (9, 5), (10, 6), (11, 9), (11, 7), (12, 10), (12, 8), (13, 5), (14, 6), (15, 13), (15, 7), (16, 14), (16, 8), (17, 13), (17, 9), (18, 14), (18, 10), (19, 17), (19, 15), (19, 11), (20, 18), (20, 16), (20, 12), (25, 5), (19, 5), (20, 6), (23, 19), (24, 20), (21, 5), (22, 6), (23, 21), (24, 22)]
PAIR_FIELDS = ('fixed','broken','fixed_pos_old_gt200','broken_pos_old_gt200',
               'entered200','left200','fixed_pos_old_gt1000','broken_pos_old_gt1000',
               'entered200_old_gt1000','left200_new_gt1000')
BANDS = ('ap1_100','ap101_200','ap201_1000','ap1001_end')
FIELDS = ('ap_all','p100','ap200','hits200','entered200','left200',*BANDS)


def boundary(x):
    fg = np.any(x != 255, axis=2)
    mirrored = np.zeros_like(fg)
    for sl in (slice(1,17), slice(-17,-1)):
        mirrored[sl,:] = mirrored[:,sl] = True
    return int(fg.sum()-fg[16:-16,16:-16].sum()), int((mirrored & fg).sum())


def adjacent(pred, z_order, rel):
    """Non-overlapping discordant pairs. Scores already have KD rounding and clamp."""
    stop = min(len(z_order),1000) // 2 * 2
    a, b = z_order[:stop].reshape(-1,2).T
    discordant = rel[a] != rel[b]
    tied = pred[BASE,a] == pred[BASE,b]
    keep = discordant & ~tied
    a, b = a[keep], b[keep]
    pos = np.where(rel[a],a,b)
    neg = np.where(rel[a],b,a)
    wins = pred[:,pos] > pred[:,neg]
    ties = pred[:,pos] == pred[:,neg]
    return (len(a), int((discordant & tied).sum()), wins.sum(1), ties.sum(1))


# A Fenwick tree counts negatives preceding each positive in BOTH orders.
# This avoids a quadratic comparison matrix and works for arbitrary KD ties.
def _cross(old, new_rank, rel, tree, out):
    old_neg = 0
    for i, photo in enumerate(old):
        k = new_rank[photo]
        if not rel[photo]:
            old_neg += 1
            while k < len(tree):
                tree[k] += 1
                k += k & -k
        else:
            both = 0
            while k:
                both += tree[k]
                k &= k-1
            out[photo] = old_neg - both


def make_counter():
    # JIT only in the benchmark process, never in the worker, probe or replay.
    from numba import njit
    return njit(_cross)


def analyze(pred, orders, top200, rel, counter=_cross):
    """KD rankings at each cutoff are independent. All AP bins use BASE photo IDs."""
    m,n = orders.shape
    ranks = np.empty_like(orders)
    rows = np.arange(m)[:,None]
    ranks[rows,orders] = np.arange(1,n+1)
    selected = np.zeros_like(orders,dtype=bool)
    selected[rows,top200] = True
    selected = selected[:,rel]
    hits = selected.sum(1)
    entered = (selected & ~selected[list(ANCHORS)]).sum(1)
    left = (selected[list(ANCHORS)] & ~selected).sum(1)
    r = ranks[:,rel]
    preceding = r.argsort(axis=1).argsort(axis=1)+1
    mass = preceding / r / max(r.shape[1],1)
    bins = np.searchsorted([100,200,1000],r[BASE])
    ap = np.array([np.bincount(bins,weights=w,minlength=4) for w in mass])
    negatives = r - preceding
    tree = np.empty(n+1,np.int32)
    out = np.empty(n,np.int32)
    changes = []
    for a,b in PAIRS:
        tree.fill(0)
        counter(orders[b],ranks[a],rel,tree,out)
        fixed = out[rel]
        broken = fixed + negatives[a] - negatives[b]
        tail = r[b]>200
        deep = r[b]>1000
        enter = selected[a] & ~selected[b]
        leave = selected[b] & ~selected[a]
        changes.append([fixed.sum(),broken.sum(),fixed[tail].sum(),broken[tail].sum(),
                        enter.sum(),leave.sum(),fixed[deep].sum(),broken[deep].sum(),
                        (enter & deep).sum(),(leave & (r[a]>1000)).sum()])
    return (np.column_stack((hits,entered,left,ap)), np.array(changes),
            adjacent(pred,orders[BASE],rel))


def paired_ci(z):
    """Class bootstrap of query means or pooled adjacent-pair accuracy."""
    n = len(z['classes'])
    draws = np.random.default_rng(42).multinomial(n,[1/n]*n,size=10000)
    labels = z['class_ids']
    result = dict(seed=42,draws=10000)
    for key,mask in [('all',labels>=0),('BASE_hits200_lt20',z['hits200'][:,BASE]<20)]:
        def total(v):
            return np.bincount(labels[mask],weights=v,minlength=n)
        count = total(None)
        den = z['adj_n'][mask]
        credit = z['adj_wins'][mask] + .5*z['adj_ties'][mask]
        row = result[key] = dict(n=int(count.sum()),classes=int((count>0).sum()),
            pairs=int(den.sum()),excluded=int(z['adj_excluded'][mask].sum()),
            accuracy=(credit.sum(0)/den.sum()).tolist() if den.sum() else None)
        def stats(d, weights):
            num, div = total(d), total(weights)
            if not div.sum(): return None
            sampled = draws@div
            ok = sampled>0
            boot = (draws@num)[ok]/sampled[ok]
            return dict(mean=float(num.sum()/div.sum()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                valid=int(ok.sum()),loo=[float((num.sum()-x)/(div.sum()-y)) if div.sum()>y else None
                                         for x,y in zip(num,div)],
                queries_up=int((d>0).sum()),queries_down=int((d<0).sum()),
                classes_up=int((num>0).sum()),classes_down=int((num<0).sum()))
        for i,(a,b) in enumerate(PAIRS):
            entry = row[MODES[a]+' minus '+MODES[b]] = {}
            for f,scale in [('ap_all',100),('ap200',100),('hits200',1)]:
                v = z[f][mask].astype(float)
                entry[f] = stats((v[:,a]-v[:,b])*scale,None)
            entry['adj_pp'] = stats((credit[:,a]-credit[:,b])*100,den)
            entry['changes'] = dict(zip(PAIR_FIELDS,z['pair_changes'][mask,i].sum(0).tolist()))
            if mask.any():
                entry['clip_band_pp'] = [float((z[f][mask,a].astype(float)-z[f][mask,b]).mean()*100) for f in BANDS]
    return result


def ledger(pred,order,top,rel):
    from .strict86 import measure
    ids=np.flatnonzero(rel)
    m,n=pred.shape
    r=np.empty_like(order);r[np.arange(m)[:,None],order]=np.arange(1,n+1)
    rp=r[:,ids];prec=rp.argsort(axis=1).argsort(axis=1)+1
    mass=prec/rp/len(ids)
    selected=np.zeros_like(order,bool);selected[np.arange(m)[:,None],top]=True
    inside=selected[:,ids]
    c=measure(pred[[1,6]],rel)
    assert np.all(c.sum((1,2))==n-len(ids)) and (c>=0).all()
    assert (c[:,0,:].sum(1)<=rp[1]-prec[1]).all()
    assert (c[:,:,0].sum(1)<=rp[6]-prec[6]).all()
    band=np.searchsorted([200,1000],rp[6])
    joint=np.stack([c[band==i].sum(0) for i in range(3)])
    # Attribute each positive's AP loss equally among the preceding negatives.
    # Exact full-order loss = (# preceding negatives)/(rank * R).
    # Include only strict shared losses; candidate ties have a separate remainder.
    denom=rp[6].astype(float)*len(ids)
    lost=np.column_stack((c[:,:,0]/denom[:,None],(rp[6]-prec[6]-c[:,:,0].sum(1))/denom))
    np.testing.assert_allclose(lost.sum(),1-mass[6].sum(),atol=1e-12)
    harm=np.stack([lost[band==i].sum(0) for i in range(3)])
    shared=c[:,0,0]>0
    bad=shared & ~inside[6]
    rows=[]
    for i in range(m):
        rows.append([bad.sum(),(bad & inside[i]).sum(),(shared & inside[6] & ~inside[i]).sum(),
                     (mass[i,bad]-mass[6,bad]).sum(),(rp[i,bad]-rp[6,bad]).sum(),
                     ((rp[i]>1000)&inside[6]).sum(),rp[i].min(),(rp[i]<rp[1]).sum(),(rp[i]>rp[1]).sum()])
    return joint,harm,np.array(rows)
