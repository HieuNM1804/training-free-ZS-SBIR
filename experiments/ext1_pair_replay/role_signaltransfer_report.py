"""Test cross-reader portability of sketch quality indicators using stored APs only."""
from .role_readspread_report import np, p, d, sha, W, ci

KEYS = ('B1','W0','fixed0','R','U','z')


def load():
    c = np.load(d/'content_measure.npz')
    r = np.load(d/'radial.npz')
    t = np.load(d/'native_support.npz')
    a = np.load(d/'role_readspread.npz')
    q = np.load(d/'role_energyclamp.npz')
    f = np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
    z = np.load(d/'refine_measure.npz')
    assert a['ck']==t['ck']==q['ck'] and a['sk']==r['sketch']==c['sketch']==q['sk']
    assert t['ev']==r['evaluator']==z['ev']==q['ev']
    for mat,n in ((a,'role_readspread'),(r,'radial'),(q,'role_energyclamp'),(z,'refine_measure')):
        assert mat['code']==sha(p.with_name(n+'.py'))
    s = r['src']
    y = r['y']
    np.testing.assert_array_equal(s,c['s'])
    np.testing.assert_array_equal(s,t['s'])
    np.testing.assert_array_equal(y,t['g'][s])
    np.testing.assert_array_equal(y,f['class_id'])
    np.testing.assert_allclose(a['x'][:,5],q['rho'],atol=3.e-8,rtol=0)
    ap = 100*np.stack([arr[:,0].astype(float) for arr in [t['B'],t['W'],f['ap_p'],
                    r['a'][3],np.load(d/'support_split.npz')['union'],z['x']]],1)
    assert ap.shape==(14179,6) and len(np.unique(s))==2500 and len(t['g'])==17100
    np.testing.assert_allclose(ap.mean(0),[68.803,74.587,69.159,72.526,75.190,78.014],
                               rtol=0,atol=.0006)
    print('AP',KEYS,np.round(ap.mean(0),6))
    return ap, y, s, (c['m']>1).sum(1), q['rho'], a['x'][:,7]


def study():
    ap, y, s, repeats, rho, coverage = load()
    idx = np.split(np.argsort(s,kind='stable'),np.cumsum(np.unique(s,return_counts=True)[1])[:-1])
    # Each permutation is independent for each method within a source. For a
    # specified comparison, fair +/- signs conditional on a non-tie follow
    # from exchangeability. Probability of three equal nonzero signs = 2/8.
    cl = np.zeros((4,25,11))
    n = np.zeros((4,25),int)
    counts = np.zeros(4,int)
    for group in idx:
        if len(group)<2:
            continue
        i,j = np.triu_indices(len(group),1)
        left,right = group[i],group[j]
        assert np.all(y[group]==y[group[0]])
        c = y[group[0]]
        direction = np.sign(rho[left]-rho[right])
        focus = np.sign(coverage[right]-coverage[left])
        base = ap[left]-ap[right]
        delta = direction[:,None]*base
        vote = delta[:,[0,3,5]]
        yes, no = (vote>0).all(1),(vote<0).all(1)
        p0 = np.prod((base[:,[0,3,5]]!=0).mean(0))/4
        pnull = p0*(direction!=0)
        same = repeats[left]==repeats[right]
        measures = np.column_stack([delta,100*(yes|no),100*yes,100*no,100*pnull,
                                    100*(direction*focus<0)])
        for k,mask in enumerate([np.ones(len(i),bool),same,same & (direction*focus>0),
                                 same & (direction*focus<0)]):
            if mask.any():
                cl[k,c] += measures[mask].mean(0)
                n[k,c] += 1
                counts[k] += int(mask.sum())
    np.testing.assert_array_equal(counts[:2],[35852,2193])
    assert n.min()>0
    p = cl/n[...,None]
    for k,name in enumerate(['all','equal','agree','disagree']):
        print(name,'pairs',counts[k],'sources',n[k].sum(),'min',n[k].min())
        g = p[k]
        np.testing.assert_allclose(g[:,6],g[:,7]+g[:,8],atol=1.e-10,rtol=0)
        for j,label in enumerate((*KEYS,'all agree','all high rho','all low rho','null','opposed')):
            ci(label, g[:,j])
        ci('agreement minus exact permutation mean',g[:,6]-g[:,9])
        for u,v in [(5,0),(5,4),(3,2),(5,3)]:
            ci(KEYS[u]+' change vs '+KEYS[v],g[:,u]-g[:,v])
    np.testing.assert_allclose(p[1,:,3].mean(),8.990312,atol=.00001)
    np.testing.assert_allclose(p[1,:,5].mean(),7.441077,atol=.00001)


if __name__=='__main__':
    study()
