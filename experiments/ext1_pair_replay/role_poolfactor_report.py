from itertools import permutations
from .role_tailword_report import np,p,d,sha,summary
from .role_b1spectrum_report import read

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];rows=[]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'poolfactor.npz'))
        assert a['code']==sha(p.with_name('role_bpoolfactor.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'];assert z.shape==(8,14179,6) and np.isfinite(z).all()
        ref=read('role_b1spectrum'+('_w' if j else ''),j)[1]
        np.testing.assert_array_equal(z[:,:,0].reshape(4,2,-1),ref)
        rows.append(z.reshape(4,2,len(y),6))
    X=np.concatenate(rows,1)
    for j,k in enumerate('bn'):
        np.testing.assert_array_equal(X[3*j,::3],np.load(d/('role_'+k+'poolcross.npz'))['a'])
    X[:,:,:,5]=X[:,:,:,2]-X[:,:,:,4]
    M=X.reshape(16,len(y),6)
    # High to low bits switch sketch order, sketch levels, photo order and photo levels.
    effects=np.zeros((4,len(y),6))
    for perm in permutations(range(4)):
        mask=0
        for j in perm:
            new=mask|(8>>j);effects[j]+=M[new]-M[mask];mask=new
    effects/=24
    np.testing.assert_allclose(effects.sum(0),M[-1]-M[0],atol=1e-10)
    names=['sketch order','sketch levels','photo order','photo levels','photo levels-order','total']
    for nm,x in zip(names,[*effects,effects[3]-effects[2],M[15]-M[0]]):
        for j,metric in [(0,'AP'),(3,'99'),(4,'pool'),(5,'excess')]:
            summary(y,nm+' '+metric,x[:,j])

if __name__=='__main__':report()
