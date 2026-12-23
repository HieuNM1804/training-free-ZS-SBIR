"""Do weights alone predict rank-local deletion utility?"""
from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for j,k in enumerate('bn'):
        tag='role_'+k+'visvar';s=np.load(d/(tag+'.npz'));u=np.load(d/('role_'+k+'tailword.npz'))
        assert s['code']==sha(p.with_name('role_bvisvar.py')) and s['caller']==sha(p.with_name(tag+'.py'))
        assert u['ref']==s['ref']==sha(d/'native_support.npz') and u['code']==sha(p.with_name('role_btailword.py'))
        assert s['ck']==u['ck']==r['ck'] and s['dev']==str(j) and s['err']<1e-5
        H=s['H'];assert H.shape==((601,32875)[j],4) and np.isfinite(H).all()
        I=u['idx'];L=u['logit'].astype(float);A=u['ap'][:,1:].astype(float)
        hi=L[:,:-2];mid=L[:,1:-1];lo=L[:,2:];assert (hi>=mid).all() and (mid>=lo).all()
        t=np.divide(mid-lo,hi-lo,out=np.full_like(mid,.5),where=hi!=lo)
        def gap(a):return a[:,1:-1]-t*a[:,:-2]-(1-t)*a[:,2:]
        U=-gap(A);v,w,z,c=H.T
        print(k,s['gpu'],'CV',H.std(0)/H.mean(0),'corr',np.corrcoef(H.T).round(4))
        q=np.random.default_rng(42).permutation(len(v));results={}
        for key,x in [('visual',v),('text',w),('raw',z),('cos',c),('shuffle',v[q]),('ratio',v/w)]:
            pred=-np.sign(gap(x[I]));val=pred*U;results[key]=val
            print(key,'agreement',(val>0).mean())
            summary(y,key,val.mean(1))
            if key=='visual':
                summary(y,'2-10',val[:,:9].mean(1));summary(y,'11-32',val[:,9:].mean(1))
            else:summary(y,'visual minus '+key,(results['visual']-val).mean(1))
if __name__=='__main__':report()
