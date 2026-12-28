import numpy as np
from attribution import debit
rng=np.random.default_rng(42)
for trial in range(180):
 n=int(rng.integers(1,80));K=6;y=0;z=rng.integers(0,K,n);ix=rng.permutation(n);scores=np.sort(rng.integers(0,40,n))[::-1];G=rng.integers(1,10,(n,K));q=rng.integers(1,10,K);col=rng.integers(-1,4,K);hit=z[ix]==0;N=hit.sum();ap=sum((np.cumsum(hit)/(np.arange(n)+1))*hit)/max(1,N);a=debit(y,ix,z,scores,ap,G,q,col);b=np.zeros_like(a)
 if not N:b[0,19]=1
 for r in np.where(hit)[0]:
  for neg in np.where(~hit[:r])[0]:
   i,j=ix[r],ix[neg];c=z[j];u=G[i,y]-G[j,y];v=G[j,c]-G[i,c];code=int(q[y]>q[c])*8+int(u>0)*4+int(v>0)*2+int(G[i,y]>G[i,c] and G[j,c]>G[j,y]);code=16 if not u*v or q[y]==q[c] else code;code=17 if scores[r]==scores[neg] else code
   if col[y]<0 or col[c]<0:b[0,18]+=1/(N*(r+1))
   else:b[int(r>9)+int(r>199),code]+=1/(N*(r+1))
 assert np.allclose(a,b,rtol=0,atol=1e-12),trial
print('180 synthetic checks passed')
