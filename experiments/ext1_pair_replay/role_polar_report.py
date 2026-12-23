"""Paired whole-gallery AP for the polar-factor transfer and rank control."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';path=d/f'role_{k}polar.npz';a=np.load(path)
    assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_bpolar.py'))
    assert a['ck']==r['ck'] and a['ev']==r['ev'] and str(a['dev'])==str(int(k=='n'))
    assert a['err']<1.e-10 and a['sv'].min()>0 and len(a['sv'])==512
    assert np.array_equal(a[h+'00'],np.load(d/f'role_{k}cycleword.npz')[h+'0'][:,:2])
    x={i:a[h+i][:,0].astype(float) for i in ['00','11','10','01','22']}
    assert all(v.shape==(len(y),) and np.isfinite(v).all() for v in x.values())
    print(h,sha(path),'min max residual %.7g %.7g %.3g'%(a['sv'].min(),a['sv'].max(),a['err']))
    for i in x:ci(i,x[i],x['00'])
    ci('vs rank control',x['10' if h=='B' else '11'],x['22'])
    ci('interaction',x['11']-x['01'],x['10']-x['00'])
if __name__=='__main__':
    for h in 'BWN':report(h)
