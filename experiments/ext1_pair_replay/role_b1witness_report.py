"""Coverage of an observable match coordinate within errors requiring outside terms."""
from .role_readspread_report import d,p,sha,np,W
from .role_b1risk_report import interval


def run(j):
    stem = 'role_b1witness'+('_w' if j else '')
    prior = d/('role_b1duel'+('_w' if j else '')+'.npz')
    risk = d/('role_b1risk'+('_w' if j else '')+'.npz')
    path = d/(stem+'.npz')
    f,a,b = [np.load(x) for x in [path,prior,risk]]
    for k in ('risk','nt','pv','inv','evaluator','source','cache','ck','ref','gpu'):
        np.testing.assert_array_equal(f[k],a[k])
    assert f['old']==sha(prior) and f['duel']==a['body'] and a['old']==sha(risk)
    assert f['code']==sha(p.with_name(stem+'.py')) and f['body']==sha(p.with_name('role_b1witness.py'))
    assert f['kind']==j and f['err']<1.e-6
    y = b['g'][b['src']]
    n = np.bincount(y)
    den = np.bincount(y,b['cost']*a['counts'][:,2]/a['N'])
    v = f['sums']
    print(stem,sha(path),f['gpu'],'weighted mass pp',round(100*den.sum()/n.sum(),5))
    assert v.shape==(25,15) and np.min(v)>-1.e-9 and np.max(v-den[:,None])<1.e-7
    np.testing.assert_allclose(v[:,3],v[:,9]+v[:,10],rtol=0,atol=1.e-8)
    assert (v[:,3]<=v[:,1]+1.e-8).all() and (v[:,3]<=v[:,2]+1.e-8).all()
    assert (v[:,2]<=v[:,4]+1.e-8).all()
    labels = ['outside','sufficient','necessary','both','oracle necessary','same winner',
              'sketch winner','negative top','positive response','both distinct','both same']
    for key,z in zip(labels,v.T):
        interval(key+' pp',100*(W@z)/(W@n))
        interval(key+' pct of M only',100*(W@z)/(W@den))
    for i,k in ((11,den),(13,v[:,3])):
        print('M only' if i==11 else 'decisive only')
        for tag,x in [('positive class',v[:,i]),('negative class',v[:,i+1]),
                      ('negative minus positive',v[:,i+1]-v[:,i])]:
            interval(tag+' rate',100*(W@x)/(W@k))
    interval('observed vs best removable pct',100*(W@v[:,2])/(W@v[:,4]))


if __name__=='__main__':
    run(0)
    run(1)
