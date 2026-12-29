from pathlib import Path
import csv,numpy as np,hashlib
rng=np.random.default_rng(42);out=[['split','mode','stat','mean','lo','hi']]
def components(D,G,V):return np.stack([V-G,V-.5*D,.5*D+G-V,V],-1)
for _ in range(100):
 e=rng.integers(0,3,(2,31))/2;m=e.mean();a=e.mean(1,keepdims=True);b=e.mean(0,keepdims=True)
 f=components(.5*np.mean((e[1]-e[0])**2),e.var(1).mean(),e.var());assert np.allclose(f,[a.var(),b.var(),(e-a-b+m).var(),e.var()])
for k in (0,1):
 z=np.load(f'p768{k}.npz');assert z['code']==hashlib.sha256(Path('p768.py').read_bytes()).hexdigest();D,G,V=z['detail'][:,:,1:4].transpose(2,0,1);x=components(D,G,V);assert x.min()>-1e-10 and np.max(abs(x[:,:,:3].sum(2)-V))<1e-10
 n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));v=x.reshape(n,20,5,4).mean(1);s=np.concatenate([v.mean(0,keepdims=True),v[idx].mean(1)])
 def add(m,name,a):
  lo,hi=np.quantile(a[1:],[.025,.975]);out.append([k+1,m,name,100*a[0],100*lo,100*hi]);print(k+1,m,name,np.round(out[-1][3:],3))
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural','CLS','diff_DD','diff_P376']):
  w=s[:,j] if j<5 else s[:,j-5]-s[:,j-3]
  for l,label in enumerate(['A_draw','B_gallery','I_interaction','V_total']):add(m,label,w[:,l])
  if j>=5:
   print('nonnegative total change',(w[:,3]>=0).sum());add(m,'share_B_drop',w[:,1]/w[:,3]);add(m,'share_A_change',s[:,j-5,0]/s[:,j-5,3]-s[:,j-3,0]/s[:,j-3,3])
with open('results769.csv','w',newline='')as file:csv.writer(file).writerows(out)
