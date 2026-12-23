from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');src=r['s'];y=r['g'][src];order=np.load(d/'role_bradexact.npz')
    assert order['code']==sha(p.with_name('role_bradexact.py')) and order['ref']==sha(d/'native_support.npz')
    b,n=[np.load(d/f'role_{k}crossbeta.npz') for k in 'bn']
    assert b['code']==n['code']==sha(p.with_name('role_bcrossbeta.py')) and b['ref']==n['ref']==order['ref']
    A,G,Q,D=[o[j][:,0].astype(float) for o in (b,n) for j in ('lin1','prob1')]
    np.testing.assert_array_equal(A,r['B'][:,0]);np.testing.assert_array_equal(D,r['W'][:,0]);np.testing.assert_array_equal(D,order['W0q'][:,0])
    gain=D-A;inter=D+A-G-Q
    np.testing.assert_allclose(100*np.array([A,G,Q,D]).mean(1),[68.802662,71.810193,68.950516,74.587376],atol=.00001,rtol=0)
    loss=order['W1both']
    harm=order['W1q'][:,0].astype(float)+order['W1g'][:,0].astype(float)-D-loss[:,0]
    for tag,v in [('gain',gain),('sketch alone',Q-A),('photo alone',G-A),('joint',inter),('mean sketch',(Q-A+D-G)/2),('mean photo',(G-A+D-Q)/2),('loss interaction magnitude',harm)]:summary(y,tag,v)
    # Disjoint source halves avoid correlation from reusing the same query's W AP.
    ids=np.unique(y);gen=np.random.default_rng(42);f=np.zeros(len(y),bool)
    for c in ids:
        u=np.unique(src[y==c]);f[y==c]=np.isin(src[y==c],gen.permutation(u)[::2])
    assert not np.intersect1d(src[f],src[~f]).size
    def cm(a,h):return np.array([a[h&(y==c)].mean() for c in ids])
    for h in (f,~f):
        x=cm(inter,h);z=cm(harm,~h);print('different sources',sum(h),sum((x>0)&(z>0)),len(ids),round(np.corrcoef(x,z)[0,1],5))
if __name__=='__main__':report()
