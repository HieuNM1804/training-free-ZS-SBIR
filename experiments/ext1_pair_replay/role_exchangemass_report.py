from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];n=np.bincount(s);u=np.flatnonzero(n>1);lab=r['g'][u]
    for k in 'BN':
        stem='role_'+k.lower();f=d/(stem+'exchangemass.npz');v=np.load(f);base=np.load(d/(stem+'exchangetop.npz'))
        assert v['code']==sha(p.with_name('role_bexchangemass.py')) and v['ref']==sha(d/'native_support.npz') and v['dev']==str(int(k=='N')) and v['ck']==r['ck']
        a,b=v['a'],v['b'];x=v[k];print(k,sha(f),len(a));assert np.array_equal(x[:,:2],base[k][:,:2]) and np.array_equal(a,base['a']) and np.array_equal(b,base['b'])
        w=np.load(d/(stem+'noun.npz'))['weight'];old=w[np.r_[a,b]]
        delta=abs(x[:,3]-old);print('max weight abs / rel',delta.max(),(delta/old).max())
        assert np.isfinite(x).all() and (x[:,3:]>0).all() and (x[:,3:]<=1).all()
        differing=np.unique(np.r_[a,b][delta>0]);print('differing sketch IDs',differing)
        clean=(delta[:len(a)]==0)&(delta[len(a):]==0)
        print('bitwise clean pairs',clean.sum())
        assert clean.sum()>0 and (k!='B' or clean.all())
        assert np.array_equal(x[:,3][np.r_[clean,clean]],old[np.r_[clean,clean]])
        assert np.array_equal(np.sign(w[a]-w[b]),np.sign(x[:len(a),3]-x[len(a):,3]))
        assert np.array_equal(v[k+'top'],np.load(d/(stem+'noun.npz'))['idx'])
        A,B=np.split(x,2);print('ties',(A[:,3]==B[:,3]).sum());assert not np.any(A[:,3]==B[:,3])
        t=np.where((A[:,3]<B[:,3])[:,None],A,B);mass=t[:,3]-t[:,4];changed=mass>0
        rel=abs(t[:,4]-t[:,5])/np.where(changed,mass,1);close=changed&(rel<.05)
        print('changed/close',changed.sum(),close.sum(),close.sum()/changed.sum(),np.quantile(rel[changed],[.25,.5,.9,.99]))
        for label,mask in [('all',mass>=0),('changed',changed),('close',close),('clean',clean),('close-clean',close&clean)]:
            b0=np.bincount(s[a],weights=mask,minlength=len(n))[u];ok=b0>0;den=W@np.bincount(lab[ok],minlength=25)
            for tag,w in [('effect',(t[:,1]-t[:,0])/2),('control',(t[:,2]-t[:,0])/2),('difference',(t[:,1]-t[:,2])/2),('relative error',rel)]:
                q=np.bincount(s[a],weights=w*mask,minlength=len(n))[u][ok]/b0[ok];z=np.bincount(lab[ok],weights=q,minlength=25);ci=100*(W@z)/den
                print(label,tag,ok.sum(),np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],4),sum(z>0))
if __name__=='__main__':main()
