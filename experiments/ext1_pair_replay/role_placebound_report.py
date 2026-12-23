"""Per-query oracle headroom on Ext1. No inference-time selection."""
from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];records=[]
    assert len(y)==14179 and len(r['g'])==17100
    def ci(key,x,m=None):
        mask=np.ones(len(y),dtype=bool) if m is None else m
        z=np.stack([np.bincount(y[mask],v[mask],minlength=25) for v in x.T],1)
        u=100*(W@z)/(W@np.bincount(y[mask]))[:,None]
        lo,hi=np.quantile(u[1:],[.025,.975],0)
        print(key,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(z>0).sum(0))))
    def summary(x):return np.c_[x.max(1),x.min(2).max(1)]
    for i,name in enumerate(('role_bbound','role_nbound')):
        f=d/(name+'.npz');v=np.load(f);a=v['ap'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev']
        assert v['ref']==sha(d/'native_support.npz') and v['dev']==str(i)
        assert v['ck']==r['ck'] and v['wb']==sha(p.with_name('role_writebind.py'))
        print(name,sha(f),v['gpu']);assert v['check'].max()<5.e-5 and v['mae'].max()<2e-7
        old=np.load(d/('role_bplace.npz','role_nplacechunk.npz')[i])
        z=np.stack([a[y==j].sum(0) for j in range(25)])
        np.testing.assert_allclose(z,old['sums'][:,:3,[0,2]],atol=1e-7,rtol=0)
        b=a[:,1:]-a[:,:1];g=b.clip(min=0);records.append(g)
        for j,h in enumerate('CU'):
            ci(h+' possible gain',g[:,j]);ci(h+' risk',(-b[:,j]).clip(min=0))
        ci('select C or U',summary(g));ci('any win', (summary(g)>0).astype(float))
    a,b=records;own=summary(np.minimum(a,b));null=np.zeros_like(own);keep=np.zeros(len(y),bool)
    for j in np.unique(s):
        q=np.flatnonzero(s==j)
        if len(q)>1:
            keep[q]=True
            null[q]=np.stack([summary(np.minimum(a[q],b[h])) for h in q]).mean(0)
    print('eligible',keep.sum());ci('shared',own);ci('eligible shared',own,keep);ci('within source permutation',null,keep);ci('aligned excess',own-null,keep)
if __name__=='__main__':main()
