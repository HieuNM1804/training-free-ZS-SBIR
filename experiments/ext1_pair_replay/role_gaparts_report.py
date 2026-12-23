"""Reassemble full AP from positive contributions with no gallery filtering."""
from .role_leader_report import d,p,sha,np,r,ci,y

def report():
    ids=np.unique(r['s']);lc=np.bincount(r['g'][ids])[y];other=np.bincount(r['g'])[y]-lc
    for dev,k in enumerate('bn'):
        ref=np.load(d/f'role_{k}gentropy.npz');f=d/f'role_{k}gaparts.npz';a=np.load(f)
        assert a['code']==sha(p.with_name('role_bgaparts.py')) and a['ref']==sha(d/'native_support.npz')
        assert a['ev']==r['ev'] and a['ck']==r['ck'] and str(a['dev'])==str(dev)
        assert a['err']<2e-6 and all(a['file'+j]==ref['file'+j] for j in 'qg')
        print(k,a['gpu'],sha(f));data=[]
        for key in ['base','full']:
            A,B,X,Y=a[key].T;assert np.array_equal(A,lc) and np.array_equal(B,other)
            assert (A>0).all() and (B>0).all() and (0<=X).all() and (X<=A).all() and (0<=Y).all() and (Y<=B).all()
            v=(X+Y)/(A+B);err=np.max(abs(v-ref[key][:,0]));print(key,'maxerr',err);assert err<1e-6
            data.append(np.stack([v,X/A,Y/B,X/(A+B),Y/(A+B)]))
        base,full=data
        for i,l in enumerate(['all','linked','unlinked','part L','part U']):ci(l,full[i],base[i])
        ci('interaction',full[2]-base[2],full[1]-base[1])
if __name__=='__main__':report()
