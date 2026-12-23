from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g']
    for k in 'BN':
        stem='role_'+k.lower()+'exchange';f=d/(stem+'vote.npz');v=np.load(f);old=d/(stem+'mass.npz');b=np.load(old)
        assert v['ref']==sha(old) and v['code']==sha(p.with_name('role_bexchangevote.py')) and b['code']==sha(p.with_name('role_bexchangemass.py'))
        A,B=np.split(b[k],2);h=A[:,3]<B[:,3];o=np.where(h,b['b'],b['a']);a=np.where(h,b['a'],b['b']);t=np.where(h[:,None],A,B);x=v['data'];assert np.array_equal(x[:,:3],t[:,3:])
        mask=(x[:,0]-x[:,1])*.05>abs(x[:,1]-x[:,2]);score=.5+.5*np.sign(np.sign(x[:,4::2]).sum(1));diff=(t[:,1]-t[:,2])/2
        for tag,key in [('source-name',(s[a],b[k+'top'][o])),('name-class',(g[s[a]],b[k+'top'][o]))]:
            _,j=np.unique(np.stack(key,1),axis=0,return_inverse=True);j=j.reshape(-1)
            def sums(ids,val):return np.bincount(ids,weights=val*mask)[ids]
            _,pair=np.unique(np.stack([j,a if tag=='source-name' else s[a]],1),axis=0,return_inverse=True);pair=pair.reshape(-1)
            def other(val):return sums(j,val)-sums(pair,val)
            n=other(np.ones(len(x)));ok=mask&(n>0);print(k,tag,ok.sum(),'unique recipients',len(np.unique(a[ok])))
            src=s[a[ok]];ids,cnt=np.unique(src,return_counts=True);y=g[ids];print('sources',len(ids));den=W@np.bincount(y,minlength=25)
            for name,v0 in [('actual',score-.5),('other',other(score)/n.clip(1)-.5),('specific',score-other(score)/n.clip(1))]:
                avg=np.bincount(src,weights=(v0*diff)[ok])[ids]/cnt;z=np.bincount(y,weights=avg,minlength=25);ci=100*(W@z)/den;print(name,np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],5),sum(z>0))
if __name__=='__main__':main()
