"""Conditional sign decomposition and separate Monte Carlo error bounds."""
from .role_readspread_report import d,p,sha,np,W
from .role_b1risk_report import interval


def report(j):
    base = 'role_b1duel'+('_w' if j else '')
    prior = d/('role_b1risk'+('_w' if j else '')+'.npz')
    path = d/(base+'.npz')
    f = np.load(path)
    r = np.load(prior)
    for key in ('source','pv','nt','inv','cache','ck','ref','evaluator','gpu'):
        np.testing.assert_array_equal(f[key],r[key])
    assert f['risk']==r['body'] and f['old']==sha(prior)
    assert f['code']==sha(p.with_name(base+'.py')) and f['body']==sha(p.with_name('role_b1duel.py'))
    assert f['N']==512 and f['seed']==42 and f['kind']==j
    assert f['err']<1.e-6 and f['check']<1.e-9
    y = r['g'][r['src']]
    n = np.bincount(y)
    cnt = f['counts'].astype(float)
    assert cnt.shape==(14179,7) and cnt.min()>=0 and (cnt[:,:5].sum(1)<=f['N']).all()
    assert (cnt[:,5]<=cnt[:,2]).all() and cnt[:,6].sum()==0
    fees = r['cost']
    bounds = 100*np.sqrt(np.log(40)/2*fees.dot(fees)/f['N'])/n.sum()
    scores = np.column_stack([np.bincount(y,fees*a/f['N']) for a in cnt.T])
    total = scores[:,:5].sum(1)
    exact = r['totals'][:,:,1,1,1].sum(1)
    gap = 100*(total-exact).sum()/n.sum()
    print(base,sha(path),f['gpu'],f['err'],f['check'])
    print('draws',int(f['N']*len(y)),'111',int(cnt[:,:5].sum()),'Hoeffding per item pp',round(bounds,6),
          'M-C pp',round(2*bounds,6),'MC minus exact',round(gap,6))
    if abs(gap)>bounds:
        print('Sample discrepancy over its 95 percent guide: investigate before use.')
    def value(name,c):
        interval(name+' pp',100*(W@c)/(W@n))
        interval(name+' fraction of 111',100*(W@c)/(W@total))
    interval('exact 111 pp',100*(W@exact)/(W@n))
    value('sampled 111',total)
    for tag,u in zip(('round','C only','M only','either','both needed','one extra in M only'),scores.T):
        value(tag,u)
    C,M = scores[:,1],scores[:,2]
    shared = (scores[:,3]+scores[:,4])/2
    np.testing.assert_allclose(C+M+2*shared+scores[:,0],total,rtol=0,atol=1.e-8)
    value('C over both orders',C+shared)
    value('M over both orders',M+shared)
    value('M minus C',M-C)
    interval('one other sufficient within M only',100*(W@scores[:,5])/(W@M))
    print('M>C classes',int((M>C).sum()))


if __name__=='__main__':
    report(0)
    report(1)
