"""Within-system equal-size controls on fixed Ext-1 scores."""
from .role_tailrank_report import np,d,lower,mean,data,summary,replay

def matched(k):
    y,ok,q,ids,size,a=data(k,True);idx=np.arange(len(y));c=ids[y];seeds=(43,44)
    z=np.load(d/f'role_{k.lower()}writepredict.npz');g=[np.random.default_rng(t).permutation(size)%16 for t in seeds]
    L=[z[k+str(t)][:,:,0] for t in seeds];R=[z[k+str(t)][:,:,1] for t in seeds];A=[a[k+str(t)] for t in seeds]
    deep=lower(L,g,c)>10
    ref=np.array(list(replay(k)))[:,0];shared=np.bincount(g[0]*16+g[1],minlength=256).reshape(16,16)
    def match(i,word,neg,offset=1):
        j=1-i;h=g[i][word];v=L[i][idx,h];eq=L[j]==v[:,None];r=eq.argmax(1)
        m=ok&(eq.sum(1)==1)&((L[i]==v[:,None]).sum(1)==1)&(r!=g[j][word])
        m&=(R[i][idx,h]==R[j][idx,r])&((shared if i==0 else shared.T)[h,r]>0)
        m&=(np.bincount(g[i])[h]==np.bincount(g[j])[r])&(r!=g[j][c])&(g[j][q]!=r[:,None]).all(1)
        if neg:
            for p in (0,1):m&=(g[p][word]!=g[p][c])&(g[p][q]!=g[p][word]).all(1)
        b=A[j][idx,r+offset]-A[i][idx,h+offset]
        if not neg and offset==1:np.testing.assert_array_equal(b[m],ref[i,m])
        return np.where(m,b,np.nan)
    real=mean(np.stack([match(i,c,False) for i in range(2)]))
    null=mean(np.stack([mean(np.stack([match(i,t,True) for t in ids if t>=0])) for i in range(2)]))
    out={'real':real,'net':real-null,'null':np.where(np.isfinite(real),null,np.nan)}
    if k=='N':
        renorm=mean(np.stack([match(i,c,False,17) for i in range(2)]));out.update(renorm=renorm,gap=real-renorm)
    for key,b in out.items():
        summary(y,k+' '+key,b);summary(y,k+' deep '+key,np.where(deep,b,np.nan))
    return y,deep,real

def report():
    y,b,x=matched('B');u,n,z=matched('N');assert np.array_equal(y,u)
    summary(y,'joint N-B',z-x);summary(y,'joint outside10 N-B',np.where(n&b,z-x,np.nan))
if __name__=='__main__':report()
