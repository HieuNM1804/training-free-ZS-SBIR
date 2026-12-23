"""Decompose the actual and permuted reference comparisons by availability."""
from .role_sourcebenefit_report import np,ci,load,d,W

def report():
    for k in 'BN':
        Q,G,s,y=load(k);lab=y[s];n=len(s);src=np.unique(s);root='role_'+k.lower()
        J=np.stack([src[y[src]==c] for c in range(25)])[lab];T=J==s[:,None];Z=G[J,0]
        r=np.load(d/(root+'signmap.npz'))['met'].astype(float);v=np.load(d/(root+'exchangemass.npz'))
        a,b=v['a'],v['b'];arr=np.full(Z.shape,np.nan)
        for i,o,u in zip(np.r_[a,b],np.r_[b,a],v[k][:,1]-v[k][:,0]):
            if Q[o,0]!=Q[i,0]:arr[i,Z[i]==Q[o,0]]=u
        second=Z==Q[:,1,None];arr=np.where(second,(r[1,:,0]-r[0,:,0])[:,None],arr)
        ok=np.isfinite(arr);take=ok[T,None];A=np.nan_to_num(arr);D=A[T,None]-A
        mask=take&ok&(Z!=Z[T,None]);total=np.zeros(n)
        print(k,'paired coverage, contribution, interval, conditional and oracle vs control')
        for key,w in [('source',take&~ok),('other',~take&ok),('different',mask)]:
            cnt=w.sum(1);x=(D*w).sum(1);total+=x/99
            t=W@np.bincount(lab,weights=cnt);u=W@np.bincount(lab,weights=x);b=100*u[t>0]/t[t>0]
            print(key,w.sum(),round(100*w.sum()/n/99,6),ci(lab,x/99),np.round([b[0],*np.quantile(b[1:],[.025,.975])],5),ci(lab,(D.clip(min=0)*w).sum(1)/99))
        assert np.allclose(total,D.sum(1)/99);print('sum',ci(lab,total))
        H=R=cnt=0
        for row,z,valid in zip(A,Z,ok):
            val,idx,num=np.unique(z[valid],return_index=True,return_counts=True)
            if len(val)<2:continue
            a=row[valid][idx];m=num.sum();dlt=m*a-num@a
            R+=num@dlt;H+=num@(dlt/(m-num));cnt+=m
        assert abs(R)<1.e-7
        print('null pairs sum, ratio of expected sketch totals',round(abs(R),8),round(100*H/cnt,5))
if __name__=='__main__':report()
