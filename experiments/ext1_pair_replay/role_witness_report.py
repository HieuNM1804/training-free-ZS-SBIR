"""Paired evaluation against concentration and permuted-name controls."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';ref=d/f'role_{k}cycleword.npz';a=np.load(ref)
    f=d/f'role_{k}witness.npz';b=np.load(f)
    assert b['ref']==sha(d/'native_support.npz') and b['code']==sha(p.with_name('role_bwitness.py'))
    assert b['body']==sha(p.with_name('role_bcycleword.py')) and b['ck']==r['ck']
    assert all(a[key]==b[key] for key in ['dev','ev','gpu'])
    x=np.array([b[h+str(i)] for i in range(4)],dtype=float)
    assert x.shape==(4,len(y),4) and np.isfinite(x).all() and np.array_equal(x[0],a[h+'0'])
    assert (b['a']>0).all() and (b['a']<=b['b']+1e-12).all() and (b['b']<=1).all()
    assert np.array_equal(b['order'],np.random.default_rng(42).permutation(32875 if k=='n' else 601))
    print(h,sha(f),'average neighborhood cosine %.6f'%np.mean(b['a']/b['b']))
    for j in range(4):print(j,' '.join('%.6f'%v for v in x[j].mean(0)*100),'tv',' '.join('%.6f'%v for v in b[h+str(j)+'tv']))
    for i in (0,2,3):ci('minus '+str(i),x[1,:,0],x[i,:,0])
    ci('AP200',x[1,:,2],x[0,:,2])
if __name__=='__main__':
    for h in 'BWN':report(h)
