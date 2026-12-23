from .role_gaprun_report import np,p,sha,d,summary

def fit(x):
    # With all two-way tables fixed the feasible line alternates by parity.
    odd=np.array([0,1,1,0,1,0,0,1],bool)
    lo=-x[:,odd].min(1);hi=x[:,~odd].min(1)
    for it in range(60):
        a=(hi+lo)*.5
        left=(x[:,odd]+a[:,None]).prod(1)<(x[:,~odd]-a[:,None]).prod(1)
        lo=np.where(left,a,lo);hi=np.where(left,hi,a)
    z=x+np.where(odd,1.,-1.)*((lo+hi)/2)[:,None]
    assert z.min()>-1e-13
    for i in [1,2,3]:np.testing.assert_allclose(z.reshape(-1,2,2,2).sum(i),x.reshape(-1,2,2,2).sum(i),atol=1e-12)
    return z

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];g=(np.unique(y)[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25));flags=(np.arange(8)[:,None]&np.array([1,2,4]))>0
    for k in 'bn':
        a=np.load(d/('role_'+k+'timeanchor.npz'));assert a['code']==sha(p.with_name('role_btimeanchor.py')) and a['ref']==sha(d/'native_support.npz')
        x=a['a'][:,64:128][:,(np.arange(64)&42)==42];w=x.sum(1);z=fit(x);print(k,'support',sum(w>0))
        def frac(label,v):
            u=g@np.stack([v,w],1);b=u[h].sum(1);print(label,np.round(100*np.array([v.sum()/w.sum(),*np.quantile(b[:,0]/b[:,1],[.025,.975])]),5))
        for i,j in [(7,flags),(0,~flags)]:
            b=(x@j).prod(1)/np.where(w>0,w*w,1)
            frac('observed '+str(i),x[:,i]);frac('independent',b);frac('pairwise',z[:,i]);frac('excess independent',x[:,i]-b);frac('excess pairwise',x[:,i]-z[:,i])
            summary(y,'excess AP',x[:,i]-z[:,i])
if __name__=='__main__':report()
