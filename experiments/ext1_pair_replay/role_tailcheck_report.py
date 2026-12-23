"""Independent rowwise check, source reweighting and finite omission bounds."""
from .role_tailpeak_report import np,d,data,replay,stat

def report():
    r=np.load(d/'native_support.npz');s=r['s']
    for k in 'BN':
        y,ok,q,ids,size,a=data(k,True);n=len(y);ref=np.array(list(replay(k)))[:,0]
        g=[np.random.default_rng(z).permutation(size)%16 for z in (43,44)]
        z=np.load(d/f'role_{k.lower()}writepredict.npz');L=[z[k+str(i)] for i in (43,44)]
        A=[a[k+str(i)] for i in (43,44)];bound=np.zeros(n);test=np.full_like(ref,np.nan)
        exact=np.full_like(ref,np.nan);allq=np.ones(n,bool)
        for i in range(n):
            for j,h in [(0,1),(1,0)]:
                ban=set(g[j][q[i]]);score=A[j][i]
                bound[i]=max(bound[i],max(score[1+t] for t in range(16) if t not in ban)-score[0])
                if not ok[i]:continue
                t=g[j][ids[y[i]]];p=L[j][i,t,0];assert t not in ban
                if sum(L[j][i,:,0]==p)!=1:continue
                v=np.flatnonzero(L[h][i,:,0]==p)
                if len(v)!=1 or v[0] in g[h][q[i]] or v[0]==g[h][ids[y[i]]]:continue
                if not np.any((g[j]==t)&(g[h]==v[0])):continue
                test[j,i]=A[h][i,1+v[0]]-score[1+t]
                if L[j][i,t,1]==L[h][i,v[0],1]:exact[j,i]=test[j,i]
        assert np.array_equal(ref,test,equal_nan=True)
        print(k,'finite bound',stat(y,allq,bound))
        for nm,m in [('logit',test),('both',exact)]:
            b=np.isfinite(m).any(0);v=np.nanmean(m[:,b],axis=0);c=np.bincount(s[b]);u=np.flatnonzero(c)
            src=np.bincount(s[b],weights=v)[u]/c[u];loo=[v[y[b]!=j].mean()*100 for j in range(25)]
            print(nm,np.isfinite(m).sum(),sum(b),len(u),stat(r['g'][u],u>=0,src),'loo',np.round([min(loo),max(loo)],4),'base',round(100*A[0][b,0].mean(),5))
if __name__=='__main__':report()
