"""Two-factor paired decomposition of the polar intervention."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';a=np.load(d/f'role_{k}polar.npz');path=d/f'role_{k}flip.npz';v=np.load(path)
    assert v['ref']==sha(d/'native_support.npz') and v['code']==sha(p.with_name('role_bflip.py'))
    assert all(np.array_equal(v[j],a[j]) for j in ['dev','ev','gpu','ck','sv']) and v['err']<1.e-10
    assert np.array_equal(a[h+'00'],np.load(d/f'role_{k}cycleword.npz')[h+'0'][:,:2])
    A,B,C=[a[h+j].astype(float) for j in ['00','10' if h=='B' else '11','22']];D=v[h+'22'].astype(float)
    assert D.shape==A.shape==(len(y),2) and np.isfinite(D).all() and D.min()>=0 and D.max()<=1
    rank=((D-A)+(B-C))/2;scale=((C-A)+(B-D))/2
    assert abs(rank+scale-(B-A)).max()<1.e-12
    print(h,sha(path))
    ci('new ranks only',D[:,0],A[:,0])
    for i in (0,1):
        for name,x in [('ranks',rank),('magnitudes',scale),('sum',B-A),('interaction',B-C-D+A),('rank - mag',rank-scale)]:
            ci(name+' '+str(i),x[:,i],np.zeros(len(y)))
if __name__=='__main__':
    for h in 'BWN':report(h)
