from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g']
    for k in 'BN':
        stem='role_'+k.lower()+'exchange';f=d/(stem+'vote.npz');v=np.load(f);old=d/(stem+'mass.npz');b=np.load(old)
        assert v['ref']==sha(old) and v['code']==sha(p.with_name('role_bexchangevote.py')) and v['dev']==str(int(k=='N'))
        assert v['ck']==r['ck'] and v['states']==np.load(d/'role_b1trace.npz')['states'] and v['err']<1e-5
        A,B=np.split(b[k],2);t=np.where((A[:,3]<B[:,3])[:,None],A,B);x=v['data'];assert np.array_equal(x[:,:3],t[:,3:])
        gap=np.log(x[:,1])-np.log(x[:,2]);err=abs(gap-x[:,3:].sum(1));print(k,sha(f),v['err'],err.mean(),err.max());assert err.max()<1e-4
        ok=(x[:,0]-x[:,1])*.05>abs(x[:,1]-x[:,2]);print('pairs',ok.sum());u=s[b['a'][ok]];n=np.bincount(u);i=np.flatnonzero(n);c=g[i];den=W@np.bincount(c,minlength=25)
        def stat(tag,z):
            a=np.bincount(u,weights=z[ok])[i]/n[i];q=np.bincount(c,weights=a,minlength=25);ci=100*(W@q)/den;print(tag,np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],4),sum(q>0))
        def vote(z):return .5+.5*np.sign(np.sign(z).sum(1))
        h,m,l=vote(x[:,4::2]),vote(x[:,5::2]),.5+.5*np.sign(gap);delta=(t[:,1]-t[:,2])/2
        for label,a in [('attn',h),('mlp',m),('logit',l)]:
            stat(label+' fraction',a);stat(label+' tie',1.*(a==.5));stat(label+' vs random',(a-.5)*delta)
        stat('attention minus mlp',(h-m)*delta);stat('attention minus logit',(h-l)*delta)
if __name__=='__main__':main()
