import numpy as np,json,hashlib
from pathlib import Path
R=Path('/kaggle/working/visual126')
def loadch(i):
 r=R/str(i);m=json.loads((r/'done.json').read_bytes());obs=[]
 for fn,k in [('vectors.npy','vec'),('obs.npz','sha')]:
  f=r/fn;assert hashlib.sha256(f.read_bytes()).hexdigest()==m[k]
 h=np.load(r/'obs.npz')['hist'];v=np.load(r/'vectors.npy',mmap_mode='r');assert v.shape==(len(h),7,512)
 return h,v
L=[loadch(i) for i in range(2)];H=np.concatenate([r[0] for r in L]);X=np.concatenate([r[1] for r in L]);Y=H[:,0];ids=H[:,1];assert len(H)==14179 and len(np.unique(ids))==2500
np.testing.assert_allclose(np.einsum('qad,qbd->qab',X[:,2:4],X[:,4:]).reshape(len(H),-1),H[:,5:],atol=1e-10)
np.testing.assert_allclose(X[:,1]-X[:,0],X[:,3],atol=1.e-6)
values=[];gmean=X[:,:2].mean(0)
for c in range(25):
 x=X[Y==c];src,g,r=np.unique(ids[Y==c],return_inverse=True,return_counts=True);n=len(x);assert len(src)==100
 base=x[:,:4];s=np.zeros((len(src),4,512));np.add.at(s,g,base);cm=base.mean(0);ss=s[g]/r[g,None,None];q=r[g]>1
 self=base[q];peer=(s[g[q]]-self)/(r[g[q],None,None]-1);other=(base.sum(0)-s[g[q]])/(n-r[g[q],None,None]);V=x[q,4:]
 def act(y):return np.einsum('qad,qbd->ab',y,V)/q.sum()
 sig=np.stack([act(b) for b in (self,peer,other)]);disp=np.stack([np.linalg.norm(z,axis=-1)**2 for z in [base[:,:2]-ss[:,:2],ss[:,:2]-cm[:2],np.broadcast_to(cm[:2]-gmean,base[:,:2].shape)]]).mean(1)
 np.testing.assert_allclose(disp.sum(0),np.square(base[:,:2]-gmean).sum(2).mean(0),atol=1e-12)
 d0=np.stack([(np.square(self-nbr).sum(2)/2).mean(0) for nbr in (peer,other)])
 values.append([int(q.sum()),sig.tolist(),disp.tolist(),d0.tolist()])
print(json.dumps(values))
