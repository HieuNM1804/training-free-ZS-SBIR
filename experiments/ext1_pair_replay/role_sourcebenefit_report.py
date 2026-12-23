"""Ext-1: exact source vs other references of the same class, post-hoc."""
from .role_sourceidentity_report import np,load,d,W

def ci(y,a):
    n=W@np.bincount(y,minlength=25);v=W@np.bincount(y,weights=a,minlength=25)
    z=100*v[n>0]/n[n>0];return np.round([z[0],*np.quantile(z[1:],[.025,.975])],5)

def report():
    for k in 'BN':
        Q,G,s,y=load(k);g=G[:,0];label=y[s];n=len(s);x=np.arange(n);src=np.unique(s)
        assert (np.bincount(y[src])==100).all()
        J=np.stack([src[y[src]==c] for c in range(25)])[label]
        T=J==s[:,None];assert (T.sum(1)==1).all()
        Z=g[J];root='role_'+k.lower();r=np.load(d/(root+'signmap.npz'))['met'].astype(float)
        first=r[1,:,0]-r[0,:,0];v=np.load(d/(root+'exchangemass.npz'))
        a,b=v['a'],v['b'];j=np.r_[a,b];o=np.r_[b,a];h=Q[o,0];D=v[k][:,1]-v[k][:,0]
        cand=[{} for _ in x]
        for ii,hh,vv in zip(j,h,D):
            if hh!=Q[ii,0]:assert abs(cand[ii].setdefault(hh,vv)-vv)<1e-10
        both=h==Q[j,1];err=max(abs(D[both]-first[j[both]]));print(k,'overlap error',err)
        for mode in ['second','others','union']:
            if mode=='union' and err>.001:continue
            if mode=='second':arr=np.where(Z==Q[:,1,None],first[:,None],np.nan)
            else:
                if mode=='union':
                    for ii in x:cand[ii][Q[ii,1]]=first[ii]
                arr=np.array([[c.get(w,np.nan) for w in row] for c,row in zip(cand,Z)])
            ok=np.isfinite(arr);take=ok[T];actual=np.nan_to_num(arr[T]);control=np.where(T,0,np.nan_to_num(arr)).sum(1)/99
            other=ok&(Z!=g[s,None]);count=other.sum(1);use=take&(count>0)
            alt=np.where(other,arr,0).sum(1)/count.clip(min=1)
            print(mode,'coverage',take.sum(),(ok&~T).sum()/99,'paired',use.sum(),len(np.unique(label[use])))
            print('true other delta',ci(label,actual),ci(label,control),ci(label,actual-control))
            if use.any():print('matched',ci(label[use],(actual-alt)[use]))
if __name__=='__main__':report()
