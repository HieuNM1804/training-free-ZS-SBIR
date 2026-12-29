from pathlib import Path
import numpy as np,csv,hashlib,itertools
R=[['split','group','term','mean','lo','hi','min_drop','max_drop']]
for k in range(2):
 z=np.load(f'p816{k}.npz');b=np.load(f'p815{k}.npz');assert z['code']==hashlib.sha256(Path('p816.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','src','ids','proof'));y=z['y'];n=y.max()+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));a=z['detail'].reshape(len(y),2,-1);prev=b['detail'];assert np.array_equal(a[:,0,:][:,[0,15,29]],prev[:,[0,7,16]]) and np.array_equal(a[:,1,0],a[:,0,0]) and np.array_equal(a[:,1,15].reshape(n,20),np.roll(a[:,0,15].reshape(n,20),-1,1));print('replay',k,z['checks'].max());assert z['checks'].max()<1e-5
 def boot(tag,name,x,w=None):
  if w is None:w=np.ones_like(x)
  num=np.bincount(y,weights=x);den=np.bincount(y,weights=w);d=num[idx].sum(1)/den[idx].sum(1);l=(num.sum()-num)/(den.sum()-den);r=[k+1,tag,name,num.sum()/den.sum(),*np.percentile(d,[2.5,97.5]),l.min(),l.max()];R.append(r);print(tag,name,np.round(r[3:],3));return num[idx].sum(1)/den[idx].sum(1)
 g=[]
 for j,tag in enumerate(('same','other')):
  v=100*a[:,j,:16];d=v[:,15]-v[:,0];sg=np.sign(d);gap=abs(d);tv=a[:,j,24:28];s=np.zeros_like(tv)
  for p in itertools.permutations(range(4)):
   i=0
   for t in p:
    h=i+(1<<t);s[:,t]+=sg*(v[:,h]-v[:,i])/24;i=h
  assert np.allclose(s.sum(1),gap);m=np.arange(len(d));win=1+(d>0).astype(int);lose=3-win;high=s[m,win];low=s[m,lose];hi=tv[m,win];lo=tv[m,lose];g.append(high-low)
  for name,x in [('gap',gap),('better',high),('weaker',low),('diff',high-low),('tvbetter',hi),('tvweaker',lo)]:boot(tag,name,x)
  for name,x,w in [('better_share',100*high,gap),('weak_share',100*low,gap)]:boot(tag,name,x,w)
  diff=boot(tag,'better_norm',high,hi)-boot(tag,'weaker_norm',low,lo);r=[k+1,tag,'normdiff',high.sum()/hi.sum()-low.sum()/lo.sum(),*np.percentile(diff,[2.5,97.5]),'', ''];print(r);R.append(r)
 boot('interaction','diff',g[0]-g[1])
with open('separate816.csv','w',newline='')as f:csv.writer(f).writerows(R)
