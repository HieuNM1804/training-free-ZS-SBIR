from pathlib import Path
import numpy as np,csv,hashlib
R=[['split','comparison','count','effect','lo','hi','contrib','contrib_lo','contrib_hi']]
for k in (0,1):
 def load(p):
  z=np.load(f'{p}{k}.npz');assert z['code']==hashlib.sha256(Path(p+'.py').read_bytes()).hexdigest();return z
 z=load('p836');b=load('p834');a=z['detail'];assert all(np.array_equal(z[t],b[t]) for t in ('ids','src','y','proof'));assert np.array_equal(a[:,:4],b['detail'][:,[0,1,2,6]]);y=z['y'].repeat(2);n=int(y.max()+1);ix=np.random.default_rng(42).integers(n,size=(10000,n));C,L=a[:,9:11].T
 def out(l,x,m=None):
  if m is None:m=y>=0
  p=np.bincount(y,weights=x*m);q=np.bincount(y,weights=m);u=p[ix].sum(1);w=q[ix].sum(1);r=[k+1,l,int(m.sum()),x[m].mean(),*np.percentile(u[w>0]/w[w>0],[2.5,97.5]),(x*m).mean(),*np.percentile(u/len(x),[2.5,97.5])];print(*r[:3],np.round(r[3:],4));R.append(r)
 for l,m in [('less',C<L),('equal',C==L),('equal_pos',(C==L)&(C>0)),('more',C>L)]:out(l,100*(a[:,2]-a[:,3]),m)
 out('matched',100*(a[:,4]-a[:,5]));out('matched_pos',100*(a[:,4]-a[:,5]),np.minimum(C,L)>0);out('coverage',100*(np.minimum(C,L)>0))
 if Path(f'p836b{k}.npz').exists():
  t=load('p836b');c=t['detail'];assert np.array_equal(c[:,:6],a[:,:6]) and np.array_equal(c[:,8:14],a[:,8:14]) and c[:,15].max()==0;out('mass',100*(c[:,6]-c[:,7]));out('mass_pos',100*(c[:,6]-c[:,7]),np.minimum(C,L)>0)
with open('counts835.csv','w',newline='')as f:csv.writer(f).writerows(R)
