from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];ix=np.arange(len(y));i,j=np.triu_indices(16,1)
    def ci(tag,x,mask):
        a=np.bincount(y[mask],weights=x[mask],minlength=25);b=np.bincount(y[mask],minlength=25)
        h=W@b;u=100*(W@a)[h>0]/h[h>0]
        print(tag,mask.sum(),np.round([u[0],*np.quantile(u[1:],[.025,.975])],4),sum(a>0))
    for k in 'BWN':
        stem='role_'+('n' if k=='N' else 'b');f=d/(stem+'writepredict.npz');a=np.load(f);b=np.load(d/(stem+'onepanel.npz'))
        assert a['code']==sha(p.with_name('role_bwritepredict.py')) and a['ref']==b['ref']==sha(d/'native_support.npz')
        assert a['ck']==r['ck'] and a['states']==np.load(d/'role_b1trace.npz')['states'] and a['dev']==str(int(k=='N'))
        print(k,sha(f));rows=[]
        for seed in (43,44):
            z=k+str(seed);L,R=a[z].transpose(2,0,1);u,v=np.argsort(-L,axis=1,kind='stable')[:,:2].T
            orig=np.load(d/'role_bnoun.npz')['idx'] if k=='B' else r[k+'qt'];fold=np.random.default_rng(seed).permutation(32875 if k=='N' else 601)%16
            assert np.array_equal(u,fold[orig]);loss=b[z][:,0,None]-b[z][:,1:17]
            def compare(h,t):
                gap=L[ix,h]-L[ix,t];sgn=np.sign(R[ix,h]-R[ix,t]);x=loss[ix,h]-loss[ix,t]
                return np.array([gap<=np.log(2),x,sgn*x,.5*(sgn-1)*x,sgn<0])
            q=compare(u,v);m=abs(L[:,i]-L[:,j])<=np.log(2);sg=np.sign(R[:,i]-R[:,j]);sl=np.sign(L[:,i]-L[:,j]);val=loss[:,i]-loss[:,j]
            other=np.stack([(m*x).sum(1)/m.sum(1).clip(1) for x in [sl*val,sg*val,.5*(sg-sl)*val,sg!=sl]])
            rows.append((q,np.vstack([m.any(1),other])))
        for tag,t in [('all',0),('near',0),('pairs',1)]:
            a1=np.stack([x[t] for x in rows]);ok=a1[:,0].astype(bool) if tag!='all' else np.ones_like(a1[:,0],bool)
            for name,x in zip(['L vs inverse','R vs inverse','R-L','disagreement'],a1[:,1:].transpose(1,0,2)):
                ci(tag+' '+name,(ok*x).sum(0)/ok.sum(0).clip(1),ok.any(0))
if __name__=='__main__':main()
