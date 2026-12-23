from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];c=np.arange(16)
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'tripcost.npz'));m=a['a'];v=m[:,:64].reshape(-1,4,16)
        assert a['code']==sha(p.with_name('role_btripcost.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        i=j*2;pre=v[:,3]*(c>=8);post=v[:,i]*((c&(1<<i))!=0)
        flags=(c&2)+((c>>(2-i))&1)
        groups=[flags==0,flags==3,(flags==1)|(flags==2)]
        delta=pre-post;np.testing.assert_allclose(delta.sum(1),m[:,64+2*i]-m[:,70],atol=1.e-6)
        for label,g in zip(['both correct','both wrong','split','all'],groups+[c>=0]):
            fixed=(pre*(post==0))[:,g].sum(1);new=(post*(pre==0))[:,g].sum(1)
            dlt=delta[:,g].sum(1);kept=dlt-fixed+new
            print(k,label,'fixed new kept',np.round(100*np.array([fixed.mean(),new.mean(),kept.mean()]),4))
            summary(y,'net',dlt);summary(y,'fixed-new',fixed-new)
        summary(y,'shared correct minus wrong',delta[:,groups[0]].sum(1)-delta[:,groups[1]].sum(1))
if __name__=='__main__':report()
