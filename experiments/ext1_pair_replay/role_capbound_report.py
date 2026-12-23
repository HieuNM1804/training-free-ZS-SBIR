"""Post hoc ceiling for selecting an unchanged or a projected query. Never used at inference."""
from .role_gaprun_report import np,p,d,sha,summary

def report():
    ref=np.load(d/'native_support.npz');y=ref['g'][ref['s']]
    for i,k in enumerate('bn'):
        s='role_'+k+'capcls';r=np.load(d/(s+'.npz'));M=r['a'].astype(float)[:,:,0]
        assert r['code']==sha(p.with_name('role_bcapcls.py')) and r['caller']==sha(p.with_name(s+'.py'))
        assert r['ref']==sha(d/'native_support.npz') and r['dev']==str(i) and r['ck']==ref['ck'] and r['ev']==ref['ev']
        np.testing.assert_array_equal(M[0],ref[k.upper()][:,0]);assert M.shape==(4,14179)
        g=M[1]-M[0];upper=np.maximum(g,0);cost=np.maximum(-g,0)
        print(k,'improved/tied/worse',int(sum(g>0)),int(sum(g==0)),int(sum(g<0)))
        np.testing.assert_allclose(M[0]+upper,np.maximum(M[0],M[1]))
        summary(y,'oracle keep or cap',upper);summary(y,'loss',cost)
        summary(y,'oracle whole class',np.where(np.bincount(y,weights=g)[y]>0,g,0))
        print('ceiling mAP',round(100*(M[0]+upper).mean(),5))
if __name__=='__main__':report()
