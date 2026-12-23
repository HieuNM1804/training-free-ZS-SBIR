"""How much of the improvement holds against the 601-word product reference?"""
from .role_b1ledger_b_report import check,read,ledger,d,p,np,W,sha,interval


def strong(j,r):
    stem = 'role_b1strong'+('_w' if j else '')
    path = d/(stem+'.npz')
    f = np.load(path)
    assert f['part']==j and f['errors'].max()<1.e-6
    for key in ('nt','pv','inv','ck','src','g','gpu','cache','ref','evaluator'):
        np.testing.assert_array_equal(f[key],r[key])
    assert f['code']==sha(p.with_name(stem+'.py')) and f['body']==sha(p.with_name('role_b1strong.py'))
    assert f['risk']==r['body'] and f['paired']==r['source']
    assert f['old']==sha(d/('role_b1risk'+('_w' if j else '')+'.npz'))
    print(stem,sha(path),f['gpu'],f['errors'].max())
    return f


def concentration(x,n):
    for label,s in [('total',x.sum(1)),('sketch',x[:,0]),('111',x[:,2])]:
        keep = np.argsort(s,kind='stable')[:-3]
        g = np.maximum(s,0)
        share = 100*(1-g[keep].sum()/g.sum())
        print(label,'median, classes up, three-class share and remainder',
              round(np.median(100*s/n),5),int((s>0).sum()),round(share,5),round(100*s[keep].sum()/n[keep].sum(),5))


def main():
    old = np.load(d/'role_metricshift.npz')
    assert old['tags'][2]=='product'
    metrics = []
    for j in (0,1):
        print('B1' if j==0 else 'W0','flag definition')
        r = np.load(d/('role_b1risk'+('_w' if j else '')+'.npz'))
        f = strong(j,r)
        y = f['g'][f['src']]
        n = np.bincount(y)
        direct = np.bincount(y,f['ap'])
        np.testing.assert_allclose(direct,old['sums'][2,:,0],atol=1.e-6,rtol=0)
        metrics.append(f['ap'])
        a = ledger(f['totals'])
        assert a.min()>-1.e-8
        np.testing.assert_allclose((a.sum(1)+direct)/n,1,atol=1.e-6,rtol=0)
        print('product and losses',round(100*direct.sum()/n.sum(),6),(100*a.sum(0)/n.sum()).round(6))
        m = read(0,r) if j else check(0,r)
        z = ledger(m['totals'][1])
        w = ledger(r['totals'] if j else m['totals'][0])
        for label,delta in [('W0 to product',w-a),('product to z',a-z)]:
            print(label)
            vals = 100*(W@delta)/(W@n)[:,None]
            interval('total',vals.sum(1))
            for tag,row in zip(['Q loses','photo','111'],vals.T):
                interval(tag,row)
            interval('111 minus rest',2*vals[:,2]-vals.sum(1))
            concentration(delta,n)
    np.testing.assert_array_equal(*metrics)


if __name__=='__main__':
    main()
