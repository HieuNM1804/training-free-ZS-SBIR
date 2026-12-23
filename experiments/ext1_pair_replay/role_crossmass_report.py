"""Recover full AP loss from false-positive crossings with no additional scoring."""
from .role_readspread_report import d,p,np,sha,W


def read(name,control):
    path = d/(name+'.npz')
    f = np.load(path)
    prior = np.load(d/('role_moments'+('_random' if control else '')+'.npz'))
    for k in ['rm','nt','ref','ck','gpu','control']:
        np.testing.assert_array_equal(f[k],prior[k])
    assert f['code']==sha(p.with_name(name+'.py')) and f['body']==sha(p.with_name('role_crossmass.py'))
    assert f['mm']==prior['body'] and f['evaluator']==prior['ev']
    assert f['ev']<1.e-6 and f['check'].max()<1.e-6
    a,n = f['sums'],f['n']
    r = np.load(d/'role_metricshift.npz')
    assert a.shape==(25,22)
    np.testing.assert_array_equal(n,r['n'])
    np.testing.assert_allclose(a[:,0]/n,r['sums'][5,:,0]/n,atol=1.e-6,rtol=0)
    np.testing.assert_allclose(a[:,1]/n,prior['sums'][:,0]/n,atol=1.e-6,rtol=0)
    b = a[:,2:12].reshape(25,5,2)
    net = b[:,:,0]-b[:,:,1]
    np.testing.assert_allclose(a[:,0]-a[:,1],net[:,0],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(b[:,2,0],a[:,12],atol=1.e-10,rtol=0)
    print(name,sha(path),f['gpu'],f['ev'],f['check'])
    def ci(key,v,den=n):
        x = 100*(W@v)/(W@den)
        print(key,'%.6f [%.6f,%.6f]'%(x[0],*np.quantile(x[1:],[.025,.975])),(v>0).sum())
    print('mAP Z H',100*a[:,:2].sum(0)/n.sum())
    print('freq rise, off, both, negative, positive then negative labels',100*a[:,14:].sum(0)/n.sum())
    for j,tag in enumerate(('all','rising','offdiag','both','negative')):
        print(tag,'loss and gain',np.round(100*b[:,j].sum(0)/n.sum(),6))
        ci(tag+' net',net[:,j])
    ci('rising minus rest',2*net[:,1]-net[:,0])
    ci('off minus rest',2*net[:,2]-net[:,0])
    ci('off fraction on loss',a[:,12],b[:,0,0])
    ci('off fraction on neighbor',a[:,13],b[:,0,0])
    ci('off minus neighbor',a[:,12]-a[:,13],b[:,0,0])


if __name__=='__main__':
    read('role_crossmass',False)
    read('role_crossmass_random',True)
