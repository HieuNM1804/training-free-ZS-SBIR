"""P124. Frozen post-score diagnostics. Estimate the same-class reference using disjoint halves."""
import numpy as np,json
from pathlib import Path
D=Path('ket-qua/anh-anh/P124');S=np.vstack((np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)))
obs=[]
for i in range(2):
 z=np.load(D/f'obs{i}.npz');n=np.bincount(z['hist'][:,0].astype(int));assert len(n)==25 and n.min()>1
 obs.append((z['U'].sum(2)/n[:,None,None],z['V']/n[:,None,None],z['D'].sum(2)/n[:,None,None]))
def test(i):
 u=obs[1-i][0];v,d=obs[i][1:];shared=(u.sum(0)-u)/24
 prod=lambda x:np.einsum('caw,cfw->caf',x,v)
 return np.stack([d,prod(shared),prod(u)-prod(shared),d-prod(u)])
A,B=test(0),test(1);z=(A+B)/2;np.testing.assert_allclose(z[0],z[1:].sum(0),atol=1e-12)
out={}
for label,arr in zip(('A_B','B_A','average'),(A,B,z)):
 out[label]={}
 for i,k in enumerate(('D','S','C','I')):
  w=arr[i];v=np.einsum('ij,jaf->iaf',S,w)/25
  out[label][k]=dict(mean=v[0].tolist(),ci=np.percentile(v[1:],[2.5,97.5],axis=0).tolist(),positive=(w>0).sum(0).tolist(),by_class=w.tolist())
  print(label,k,'old',np.round([v[0,0,0],*np.percentile(v[1:,0,0],[2.5,97.5])],7),int((w[:,0,0]>0).sum()))
f=D/'cross_posthoc.json';b=json.dumps(out,indent=1).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
