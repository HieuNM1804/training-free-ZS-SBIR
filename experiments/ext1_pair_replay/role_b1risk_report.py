"""Exact loss budget under disjoint oracle panels. Query-cluster paired intervals."""
from .role_readspread_report import d,p,sha,np,W


def interval(tag,z):
    print(tag,'%.5f [%.5f,%.5f]'%(z[0],*np.quantile(z[1:],[.025,.975])))


def report(j):
    stem = 'role_b1risk'+('_w' if j else '')
    path = d/(stem+'.npz')
    f = np.load(path)
    ref = np.load(d/('role_b1penult'+('_w' if j else '')+'.npz'))
    for key in ('nt','pv','inv','ref','cache','gpu','src','ck','g','evaluator'):
        np.testing.assert_array_equal(f[key],ref[key])
    for k,name in [('code',stem),('body','role_b1risk'),('source','role_b1paired')]:
        assert f[k]==sha(p.with_name(name+'.py'))
    assert f['kind']==j and f['err']<1.e-6
    y = f['g'][f['src']]
    n = np.bincount(y)
    ix = np.unique(f['src'])
    assert np.array_equal(ix,np.flatnonzero(f['fold']>=0))
    for k in range(4):
        assert np.all(np.bincount(f['g'][f['fold']==k])==25)
    delta = f['cost']+f['ap'].astype(float)-1
    assert abs(delta).max()<1.e-6
    np.testing.assert_array_equal(f['ap'],ref['values'][3,:,0])
    a = f['totals']
    den = a.reshape(25,-1).sum(1)
    np.testing.assert_allclose(den,np.bincount(y,f['cost']),atol=1.e-6,rtol=0)
    assert a.shape==(25,25,2,2,2) and a.min()>-1.e-8
    assert f['auc'].min()>=-1.e-8 and (f['auc']-a.sum((3,4))).max()<1.e-8
    print(stem,f['gpu'],sha(path),'max error',f['err'],abs(delta).max())
    print('mAP',round(100*f['ap'].astype(float).mean(),6),'fee',round(100*den.sum()/n.sum(),6))
    print('QPN: losses then share')
    table = a.sum(1).reshape(25,8)
    for k in range(8):
        v = W@table[:,k]
        print(format(k,'03b'),round(100*v[0]/(W@n)[0],6),round(100*v[0]/(W@den)[0],6))
    fail = table[:,:4].sum(1)
    rest = table[:,4:7].sum(1)
    ok = table[:,7]
    np.testing.assert_allclose(fail+rest+ok,den,rtol=0,atol=1.e-7)
    for label,z in [('Q fails',fail),('Q wins camera fails',rest),('all win',ok),
                    ('either camera fails',den-table[:,3]-ok),('same names',f['collision'].sum(1))]:
        interval(label+' mAP',100*(W@z)/(W@n))
        interval(label+' share',100*(W@z)/(W@den))
    auc = f['auc'].sum(1)
    allauc = 100*(W@auc.sum(1))/(W@den)
    free = f['free'].sum(1)/24
    uniform = 100*(W@free[:,1])/(W@n)
    byclass = 100*W@(free[:,1]/n)
    interval('unweighted accuracy',100*(W@free[:,0])/(W@n))
    interval('equal class AUC',byclass)
    interval('query-weighted uniform rivals AUC',uniform)
    interval('risk-weighted AUC',allauc)
    interval('drop vs equal classes',byclass-allauc)
    interval('drop vs uniform rivals',uniform-allauc)
    interval('risk AUC Q loses',100*(W@auc[:,0])/(W@fail))
    interval('risk AUC Q wins',100*(W@auc[:,1])/(W@(den-fail)))
    return f['fold']


if __name__=='__main__':
    np.testing.assert_array_equal(report(0),report(1))
