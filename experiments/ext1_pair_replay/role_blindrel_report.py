from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];ix=np.arange(len(s));i,j=np.triu_indices(16,1)
    assert len(y)==14179 and len(r['g'])==17100
    n=np.bincount(s);unique=np.flatnonzero(n>1);ok=n[s]>1
    def stat(k,x,src=False):
        lab=y
        if src:
            x=np.bincount(s,weights=x)[unique]/n[unique];lab=r['g'][unique]
        q=100*(W@np.bincount(lab,weights=x))/(W@np.bincount(lab))
        print(k,np.round([q[0],*np.quantile(q[1:],[.025,.975])],4))
    for k in 'BWN':
        stem='role_'+('n' if k=='N' else 'b');f=d/(stem+'blindrel.npz');a=np.load(f);b=np.load(d/(stem+'onepanel.npz'))
        print(k,sha(f),a['gpu'],len(unique));assert a['code']==sha(p.with_name('role_bblindrel.py')) and b['code']==sha(p.with_name('role_bonepanel.py'))
        assert a['ref']==b['ref']==sha(d/'native_support.npz') and a['ck']==r['ck'] and a['dev']==str(int(k=='N'))
        rows=[]
        for seed in [43,44]:
            t=k+str(seed);x=a[t];L=b[t][:,0,None]-b[t][:,1:17];assert x.shape==(14179,16,3) and np.isfinite(x).all()
            winner=x.argmax(1);assert np.array_equal(winner[:,0],(np.random.default_rng(seed).permutation(32875 if k=='N' else 601)%16)[np.load(d/'role_bnoun.npz')['idx'] if k=='B' else r[k+'qt']])
            arr=[]
            for h in range(3):
                f=x[:,:,h];u=winner[:,h];m=L[ix,u];a1=(m==L.max(1));low=-L[ix,f.argmin(1)]
                tau=(np.sign(f[:,i]-f[:,j])*np.sign(L[:,i]-L[:,j])).mean(1)
                total=np.zeros((len(n),16));np.add.at(total,s,L)
                diff=m-(total[s,u]-m)/np.maximum(1,n[s]-1)
                arr.append(np.array([m,a1,low,tau,diff]))
            rows.append(arr)
        z=np.mean(rows,axis=0)
        for label,m in zip(['direct','heldout','permuted','heldout-direct','heldout-permuted'],[*z,z[1]-z[0],z[1]-z[2]]):
            for col,x0 in zip(['loss','hit','low','tau','same-source excess'],m):stat(label+' '+col,x0,col.startswith('same'))
            stat(label+' source-loss',m[0],True)
if __name__=='__main__':main()
