from pathlib import Path
import numpy as np,hashlib,itertools,sys
p=Path(__file__).parent;g=p/'group.npy';assert hashlib.sha256(g.read_bytes()).hexdigest()=='cc7257f7d0396f60b014b7d332477a8488c44d842946b308e79b37662f627514'
G=np.load(g)[:,[0,8,1,2]]/100;out=[]
for i,j in itertools.combinations(range(25),2):
 x,y=(slice(100*k,100*(k+1)) for k in (i,j))
 d=lambda z:z[:,x,None]-z[:,None,y]
 u=d(G[i]);v=-d(G[j]);F=d((G.sum(0)-G[i]-G[j])/23);C=(u+v)/2;D=(u-v)/2
 conflict=(C>0)&(abs(D)>C);secure=(np.minimum(abs(u),abs(v))>.020001)&(C>.020001)
 ans=[]
 for robust in (False,True):
  for sel in (np.ones_like(conflict[0]),conflict[0],conflict[-1]):
   k=sel if not robust else sel&secure.all(0)
   ans.append(np.stack([a[:,k].sum(1)for a in [np.ones_like(C),D**2,(D-F)**2,(u>0)&(v>0),conflict]],axis=1))
 out.append(ans)
np.savez_compressed(p/'classes165.npz',data=np.array(out))
