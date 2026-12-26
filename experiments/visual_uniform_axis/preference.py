"""Only receives two aggregate cosine margins and source win rates after evaluation."""
import numpy as np

def project(B,D,U,V):
    z=U-V;num=((B-D)*z).sum(1);den=(z*z).sum(1)
    s=np.divide(num,den,out=np.zeros_like(num),where=den>0)
    offset=(B-s[:,None]*U)[:,1]
    return np.where(den==0,0,np.sign(offset)),s,np.linalg.norm(B-D-s[:,None]*z,axis=1)

def analyze(names,source,y,M,wins):
    B,D,R,S,U,V=M.transpose(1,0,2)
    sign,s,err=project(B,D,U,V);other,rho,err2=project(R,S,U,V)
    W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
    groups=[[]for _ in range(25)];ns=0
    ix=np.lexsort((names,source));blocks=np.split(ix,np.cumsum(np.bincount(source))[:-1])
    for a in blocks:
        if len(a)<2:continue
        i=a[0];rest=a[1:];ns+=len(rest);assert (y[a]==y[i]).all()
        groups[y[i]].append([sign[i],*wins[rest].mean(0),np.mean(sign[i]==sign[rest]),np.mean(sign[i]==other[rest])])
    assert all(groups)
    def effect(A):
        mu=A.mean(0);dif=(A[:,0,None]*A[:,1:3]).mean(0)
        return np.r_[dif,dif-mu[0]*mu[1:3],mu[3:]]
    E=np.array([effect(np.array(g))for g in groups]);ci=np.quantile(W@E/25,[.025,.975],axis=0)
    ok=(ci[0,:2]>0)&((E[:,:2]>0).sum(0)>=17)&(ci[0,2:4]>0)
    return dict(n=ns,groups=list(map(len,groups)),means=E.mean(0).tolist(),ci=ci.tolist(),up=(E>0).sum(0).tolist(),classes=E.tolist(),passed=ok.tolist(),zero=int(sum(sign==0)),s_range=[float(s.min()),float(s.max())],rho_range=[float(rho.min()),float(rho.max())],residuals=np.quantile(np.c_[err,err2],[.5,.99,1],axis=0).tolist())
