from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';f=d/f'role_{k}lnshift.npz';a=np.load(f);v=np.load(d/f'role_{k}affine.npz')
    assert a['code']==sha(p.with_name('role_blnshift.py')) and a['ref']==sha(d/'native_support.npz')
    assert all(a[j]==v[j] for j in ['fileq','fileg','ev','ck','dev','gpu'])
    def ap(x):
        assert x.shape==(len(y),3) and np.isfinite(x).all()
        return x[:,0].astype(float)
    A=ap(v[h+'4']);F=ap(a['Bquery'] if h=='B' else v[h+'2']);D=ap(a[h+'rank']);C=ap(a[h+'scale'])
    rank=(D-A+F-C)/2;scale=(C-A+F-D)/2
    assert abs(rank+scale-(F-A)).max()<1e-10
    print(h,sha(f));ci('no shift',F,A);ci('only ranks',D,A);ci('only scale',C,A)
    if h=='B':ci('gallery only',ap(a['Bgallery']),A)
    for name,x in [('rank',rank),('magnitude',scale),('interaction',A+F-D-C),('rank - mag',rank-scale)]:ci(name,x,np.zeros(len(y)))
if __name__=='__main__':
    for h in 'BWN':report(h)
