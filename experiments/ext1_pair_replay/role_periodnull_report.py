"""Paired diagnostic of pre-EOT text states. No benchmark scoring."""
from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];assert len(y)==14179
    for i,l in enumerate('bn'):
        name='role_'+l+'period';f=d/(name+'.npz');v=np.load(f);g=d/('role_'+l+'axis.npz');X=np.load(g)['data']
        assert v['code']==sha(p.with_name(name+'.py')) and v['ck']==r['ck'] and v['tok']==r[['tok','ids'][i]]
        assert v['ref']==sha(g) and v['dev']==str(i) and v['err'].max()<1e-5
        idx=v['idx'];w=v['weight'];a=v['a'];assert np.isfinite(a).all() and a.shape==(14179,4)
        np.testing.assert_allclose(w,X[:,-1],atol=1e-6,rtol=0)
        order=np.lexsort((w,idx,y));key=y*40000+idx
        groups=np.split(order,np.flatnonzero(np.diff(key[order]))+1)
        m,n=np.concatenate([z[:2*(len(z)//2)].reshape(-1,2) for z in groups]).T
        assert (key[m]==key[n]).all() and (w[m]<=w[n]).all() and np.unique(np.r_[m,n]).size==2*len(m)
        print(name,sha(f),v['gpu'],v['err']);print('pair count',len(m),'coverage',2*len(m)/len(y),'prob gap',np.mean(w[n]-w[m]))
        cnt=np.bincount(y[m]);assert cnt.size==25 and cnt.min()>0
        def ci(label,x):
            z=np.stack([np.bincount(y[m],q,minlength=25) for q in x.T],1)
            u=100*(W@z)/(W@cnt)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],0)
            print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(z>0).sum(0))))
        b,h,z=X[:,:12].reshape(len(y),3,4)[:,:,[0,2]].transpose(1,0,2)
        old=np.load(d/('role_'+l+'noun.npz'))
        np.testing.assert_allclose(a[:,0],old['a'][:,1],rtol=0,atol=1e-6)
        assert np.array_equal(idx,old['idx'])
        print('H abs max/mean',abs(h[m]-h[n]).max(0),abs(h[m]-h[n]).mean(0))
        for k,j in [('HB',h-b),('opportunity',(h-b).clip(min=0))]:
            gain=(j[n]-j[m])[:,None,:]*np.sign(a[n]-a[m])[:,:,None]
            ci(k+' positive',.5*(j[n].clip(min=0)+j[m].clip(min=0)))
            for s,o in enumerate(['period','common','shuffle','unique']):
                ci(k+' '+o,gain[:,s])
                if s:ci(k+' over '+o,gain[:,0]-gain[:,s])
if __name__=='__main__':main()
