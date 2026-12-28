"""Evaluator only. Attribute lost precision to every preceding negative."""
import numpy as np

def debit(y,ix,labels,score,ap,G,q,col):
    # columns 0..15 encode flags Q P B C. Last four are ties and missing cases.
    z=labels[ix]; pos=np.flatnonzero(z==y);N=len(pos);c=len(col)
    out=np.zeros((3,20),dtype='f8')
    if N==0:
        out[0,19]=1.;assert abs(ap)<1.e-7;return out
    adj=np.zeros(len(ix));adj[pos]=1./(N*(pos+1))
    totals=adj[::-1].cumsum()[::-1]; totals[z==y]=0
    assert abs(totals.sum()+ap-1)<2.e-6
    if col[y]<0:out[0,18]=totals.sum();return out
    gy=G[ix,y]; rows=ix[pos]
    for j in range(c):
        if j==y:continue
        neg=np.flatnonzero((z==j)&(totals>0))
        if not len(neg):continue
        if col[j]<0:out[0,18]+=totals[neg].sum();continue
        for start in range(0,len(pos),128):
            r=pos[start:start+128]; rr=ix[r];nn=ix[neg];after=neg[None,:]<r[:,None]
            P=gy[r,None]-gy[neg][None,:];B=G[nn,j][None,:]-G[rr,j,None]
            C=(G[rr,y]>G[rr,j])[:,None]&(G[nn,j]>G[nn,y])[None,:]
            flags=8*int(q[y]>q[j])+4*(P>0)+2*(B>0)+C
            flags[(P==0)|(B==0)|(q[y]==q[j])]=16
            flags[score[r,None]==score[neg][None,:]]=17
            bucket=flags.astype('i4')+20*((r>9).astype('i4')+(r>199).astype('i4'))[:,None]
            weights=after*adj[r,None]
            out+=np.bincount(bucket.ravel(),weights.ravel(),minlength=60).reshape(3,20)
    assert abs(out.sum()+ap-1)<2.e-6,(out.sum(),ap)
    return out
