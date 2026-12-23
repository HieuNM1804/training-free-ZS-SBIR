from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];c=np.arange(64);g=(np.unique(y)[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25));mm=[]
    def stat(x):
        v=g@x;return np.concatenate(([v.sum()],v[h].sum(1)))
    def ci(x):return np.round(100*np.array([x[0],*np.quantile(x[1:],[.025,.975])]),4)
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'timeanchor.npz'));m=a['a'];v=m[:,:128].reshape(-1,2,64)
        assert a['code']==sha(p.with_name('role_btimeanchor.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        assert m.shape==(14179,140) and np.isfinite(m).all()
        mm.append(m[:,128:].reshape(-1,3,4)[:,::1-2*j])
        ref=np.load(d/('role_'+k+'tripcost.npz'))['a']
        t0=(c%2)*8+(c//8%2)*2+(c//2%2)*(1+3*j)+(c//32)*(4-3*j)
        for i,b in enumerate([3,2*j]):
            result=v[:,i]@(t0[:,None]==np.arange(16)).astype(float)
            np.testing.assert_allclose(result,ref[:,16*b:16*b+16],atol=1e-9)
        print(k,a['gpu']);pre=v[:,0]*(c%2);post=v[:,1]*(c//2%2)
        np.testing.assert_allclose((pre-post).sum(1),m[:,130]-m[:,128],atol=1e-6)
        for label,fl in [('early',20),('late',40),('stable',60)]:
            ratios=[]
            for name,mask in [('right',(c&fl)==0),('wrong',(c&fl)==fl)]:
                x=pre[:,mask].sum(1);z=post[:,mask].sum(1);f=(pre*(post==0))[:,mask].sum(1)
                ratios.append(1-stat(z)/stat(x))
                print(label,name,'initial',round(100*x.mean(),4),'fixed',ci(stat(f)/stat(x)),'net',ci(ratios[-1]))
                summary(y,'delta',x-z)
            print('net difference',label,ci(ratios[0]-ratios[1]))
    np.testing.assert_array_equal(*mm)
if __name__=='__main__':report()
