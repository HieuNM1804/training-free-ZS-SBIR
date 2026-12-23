"""Exact AP accounting using the identical W0 signs for every method."""
from .role_readspread_report import d,p,sha,np,W
from .role_b1risk_report import interval


def ledger(a):
    by = a.sum(1).reshape(25,8)
    return np.stack([by[:,:4].sum(1),by[:,4:7].sum(1),by[:,7]],1)


def read(part,r):
    name = 'role_b1ledger'+('_ctrl' if part else '')
    path = d/(name+'.npz')
    f = np.load(path)
    assert f['part']==part and f['errors'].max()<1.e-6
    for key in ('ck','pv','nt','evaluator','src','g','ref','cache','gpu'):
        np.testing.assert_array_equal(f[key],r[key])
    assert f['old']==sha(d/'role_b1risk_w.npz') and f['paired']==r['source']
    for key,stem in [('code',name),('body','role_b1ledger'),('rm','refine_measure'),('risk','role_b1risk')]:
        assert f[key]==sha(p.with_name(stem+'.py'))
    assert f['risk']==r['body']
    assert list(f['tags'])==[['B1','z'],['h','U']][part]
    print(name,sha(path),f['gpu'],f['errors'].max())
    return f


def main():
    r = np.load(d/'role_b1risk_w.npz')
    old = np.load(d/'role_metricshift.npz')
    y = r['g'][r['src']]
    n = np.bincount(y)
    np.testing.assert_array_equal(n,old['n'])
    items = {'W0':(r['ap'],r['totals'])}
    for i in (0,1):
        f = read(i,r)
        for k,v,t in zip(f['tags'],f['ap'],f['totals']):
            items[k] = v,t
    np.testing.assert_array_equal(items['B1'][0],np.load(d/'role_b1risk.npz')['ap'])
    u = {}
    print('mAP, three costs, maximum disagreement')
    for k,(v,t) in items.items():
        w = ledger(t)
        direct = np.bincount(y,v.astype(float))
        o = old['sums'][list(old['tags']).index(k),:,0]
        np.testing.assert_allclose(direct,o,atol=1.e-6,rtol=0)
        err = np.abs((w.sum(1)+direct)/n-1).max()
        assert err<1.e-6 and w.min()>-1.e-8
        print(k,round(100*v.astype(float).mean(),6),(100*w.sum(0)/len(y)).round(6),err)
        u[k] = w
    for a,b in [('B1','W0'),('W0','z'),('W0','U'),('U','z'),('h','z'),('B1','z')]:
        z = u[a]-u[b]
        print(a,'to',b)
        total = z.sum(1)
        vals = 100*(W@z)/(W@n)[:,None]
        x = vals.sum(1)
        interval('total',x)
        for name,row in zip(['Q loses','camera','111'],vals.T):
            interval(name,row)
        for j in [0,2]:
            interval(('Q loses','camera','111')[j]+' minus rest',2*vals[:,j]-x)
        print('positive classes total and by cause',int((total>0).sum()),(z>0).sum(0))


if __name__=='__main__':
    main()
