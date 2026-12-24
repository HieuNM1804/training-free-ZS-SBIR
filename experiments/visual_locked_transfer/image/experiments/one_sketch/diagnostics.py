"""P86 evaluator only. Order changes are KD; strict comparisons are separate."""
import numpy as np
MODES=('CLIP', 'FP', 'Qproj', 'P01', 'Psham')
BASE=0
ANCHORS=(0,)*5
PAIRS=[(1,0),(2,0),(2,1),(3,0),(3,1),(3,2),(3,4),(4,1)]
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


