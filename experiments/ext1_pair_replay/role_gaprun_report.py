from .role_tailword_report import np,p,d,sha,summary
from itertools import permutations

def read():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];rows=[]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'gaprun.npz'));m=a['a']
        assert a['code']==sha(p.with_name('role_bgaprun.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        assert m.shape==(8+j,14179,13) and np.isfinite(m).all()
        old=np.load(d/('role_'+k+'poolfactor.npz'))['a']
        if j:old=np.concatenate((old,np.load(d/'role_npoolstage.npz')['a'][1:]))
        np.testing.assert_array_equal(m[:,:,:2],old[:,:,:2]);assert (abs(m[:,:,2]-m[:,:,3])<=m[:,:,4]/2+1e-6).all()
        print(k,a['gpu'],np.max(abs(m[:,:,2].mean(1)-old[:,:,3].mean(1))))
        rows.append(m[:8].reshape(4,2,len(y),13))
    M=np.concatenate(rows,1).reshape(16,len(y),13);v=np.zeros_like(m[0])
    for order in permutations(range(4)):
        mask=0
        for bit in order:
            if bit==0:v+=M[mask+1]-M[mask]
            mask|=1<<bit
    return y,M[0],M[-1],m[-1],v/24

def report():
    y,B,W,Z,V=read()
    for name,x in [('B',B),('W',W),('Z',Z)]:print(name,x.mean(0))
    for name,x in [('W-B',W-B),('Z-B',Z-B),('levels',V)]:
        print(name)
        for j,l in enumerate('AP P100 win sep same k0 k1 first0 first1 prec0 prec1 AUC0 AUC1'.split()):
            summary(y,l,x[:,j]/(100 if j in [5,6] else 1))
        summary(y,'inside',x[:,2]-x[:,3]);summary(y,'sep-half',x[:,3]-.5*x[:,2])
        for j in [5,7,9,11]:summary(y,'source-other '+str(j),(x[:,j]-x[:,j+1])/(100 if j==5 else 1))
if __name__=='__main__':report()
