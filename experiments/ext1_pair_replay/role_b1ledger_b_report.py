"""Recompute each assigned contrast under B1 as well as W0, with identical AP."""
from .role_b1ledger_report import ledger,read,d,p,np,W,sha,interval


def check(part,r):
    name = 'role_b1ledger_b'+('_ctrl' if part else '')
    path = d/(name+'.npz')
    f = np.load(path)
    assert f['part']==part and f['errors'].max()<1.e-6
    for key in ('ck','pv','nt','inv','evaluator','src','g','ref','cache','gpu'):
        np.testing.assert_array_equal(f[key],r[key])
    assert f['old']==sha(d/'role_b1risk.npz') and f['paired']==r['source']
    for key,stem in [('code',name),('body','role_b1ledger_b'),('original','role_b1ledger'),
                     ('rm','refine_measure'),('risk','role_b1risk')]:
        assert f[key]==sha(p.with_name(stem+'.py'))
    assert f['risk']==r['body']
    assert list(f['tags'])==[['W0','z'],['h','U']][part]
    print(name,sha(path),f['gpu'],f['errors'].max())
    return f


def main():
    b,w = (np.load(d/(k+'.npz')) for k in ('role_b1risk','role_b1risk_w'))
    y = w['g'][w['src']]
    n = np.bincount(y)
    np.testing.assert_array_equal(b['fold'],w['fold'])
    refs = [{'B1':(b['ap'],b['totals'])},{'W0':(w['ap'],w['totals'])}]
    for i in (0,1):
        for u,f in zip(refs,[check(i,b),read(i,w)]):
            for k,v,t in zip(f['tags'],f['ap'],f['totals']):
                u[k] = v,t
    print('B1 as fixed reference')
    maps = {}
    for k in refs[0]:
        v,t = refs[0][k]
        np.testing.assert_array_equal(v,refs[1][k][0])
        maps[k] = np.stack([ledger(r[k][1]) for r in refs])
        actual = np.bincount(y,v.astype(float))
        err = np.abs((maps[k].sum(2)+actual)/n-1).max()
        assert err<1.e-6 and maps[k].min()>-1.e-8
        print(k,round(100*v.astype(float).mean(),6),(100*maps[k][0].sum(0)/len(y)).round(6),err)
    for a,k in [('B1','W0'),('W0','z'),('W0','U'),('U','z'),('h','z'),('B1','z')]:
        print(a,'to',k)
        z,v = maps[a]-maps[k]
        np.testing.assert_allclose(z.sum(1),v.sum(1),rtol=0,atol=1.e-6)
        vals = 100*(W@z)/(W@n)[:,None]
        x = vals.sum(1)
        interval('total',x)
        for name,row in zip(['Q loses','camera','111'],vals.T):
            interval(name,row)
        for j in [0,2]:
            interval(('Q loses','camera','111')[j]+' minus rest',2*vals[:,j]-x)
            interval('B1 vs W0 definition delta '+str(j),100*(W@(z[:,j]-v[:,j]))/(W@n))
        print('positive classes by cause',(z>0).sum(0))


if __name__=='__main__':
    main()
