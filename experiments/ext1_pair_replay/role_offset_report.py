"""Per-image cancellation before positive normalization. Class labels only for CIs."""
from .role_leader_report import d,p,sha,np,r,y,W

def analyze(tag):
    key='n' if tag=='N' else 'b';path=d/f'role_{key}offset.npz';z=np.load(path);v=np.load(d/f'role_{key}affine.npz')
    assert z['code']==sha(p.with_name('role_boffset.py')) and z['ref']==sha(d/'native_support.npz')
    assert all(z[j]==v[j] for j in ['fileq','fileg','dev','ev','ck','gpu'])
    print(tag,sha(path))
    if tag=='B':print('fraction after projection',z['fraction'])
    for side,lab in [('q',y),('g',r['g'])]:
        a=z[tag+side];assert a.shape==(len(lab),10) and np.isfinite(a).all() and a[:,9].max()<1e-10
        ids=a[:,:3].astype(int).T;assert np.array_equal(ids.T,a[:,:3])
        assert ids.min()>=0 and ids.max()<(32875 if tag=='N' else 601)
        def eff(u):
            freq=np.bincount(u)/len(u);return 1/(freq@freq)
        print(side,'effective before after shuffled',' '.join('%.3f'%eff(u) for u in ids))
        denom=W@np.bincount(lab)
        def row(name,x):
            e=(W@np.bincount(lab,weights=x))/denom
            print(name,'%.6f [%.6f,%.6f]'%(e[0],*np.quantile(e[1:],[.025,.975])))
        for i,name in enumerate(['cos','drop','opt','cos_perm','drop_perm','opt_perm'],3):row(name,a[:,i])
        row('excess drop',a[:,4]-a[:,7]);row('changed',(ids[0]!=ids[1]).astype(float))
        row('beneficial sign',(a[:,4]>0).astype(float))
if __name__=='__main__':
    for tag in 'BWN':analyze(tag)
