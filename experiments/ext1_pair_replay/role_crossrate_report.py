from .role_gaprun_report import np,p,sha,d

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];c=np.arange(16);g=(np.unique(y)[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25))
    def stat(x):
        v=g@x;return np.concatenate(([v.sum()],v[h].sum(1)))
    def ci(x):return np.round(100*np.array([x[0],*np.quantile(x[1:],[.025,.975])]),4)
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'tripcost.npz'));m=a['a'];v=m[:,:64].reshape(-1,4,16)
        assert a['code']==sha(p.with_name('role_btripcost.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        i=j*2;pre=v[:,3]*(c>=8);post=v[:,i]*((c&(1<<i))!=0);flags=(c&2)+((c>>(2-i))&1)
        ratios=[]
        for key,mask in [('right',flags==0),('wrong',flags==3),('split',(flags==1)|(flags==2))]:
            x=stat(pre[:,mask].sum(1));z=stat(post[:,mask].sum(1))
            f=stat((pre*(post==0))[:,mask].sum(1))
            print(k,key,'initial loss',round(100*x[0]/len(y),4),'corrected',ci(f/x),'net reduction',ci(1-z/x));ratios.append((f/x,1-z/x))
        for i in range(2):print('right-wrong',i,ci(ratios[0][i]-ratios[1][i]))
if __name__=='__main__':report()
