from pathlib import Path
import numpy as np,csv,hashlib,itertools
R=[['split','group','term','mean','lo','hi','min_drop','max_drop']]
for k in range(2):
 z=np.load(f'p817{k}.npz');b=np.load(f'p816{k}.npz');assert z['code']==hashlib.sha256(Path('p817.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','src','ids','proof','detail'));y=z['y'];n=y.max()+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));a=z['detail'].reshape(len(y),2,-1);f=z['fap'].reshape(len(y),2,2,16).astype(float)*100;print('sizes',z['sizes'].sum(1),'n',len(y));assert z['sizes'].sum()==len(z['side']) and z['sizes'].min()>0 and z['checks'].max()<1e-5
 def boot(tag,name,x,w=None):
  if w is None:w=np.ones_like(x)
  num=np.bincount(y,weights=x);den=np.bincount(y,weights=w);d=num[idx].sum(1)/den[idx].sum(1);l=(num.sum()-num)/(den.sum()-den);r=[k+1,tag,name,num.sum()/den.sum(),*np.percentile(d,[2.5,97.5]),l.min(),l.max()];R.append(r);print(tag,name,np.round(r[3:],3));return num[idx].sum(1)/den[idx].sum(1)
 g=[]
 for j,tag in enumerate(('same','other')):
  v=f[:,j];d=v[:,:,15]-v[:,:,0];tv=a[:,j,24:28];S=np.zeros((*d.shape,4))
  for p in itertools.permutations(range(4)):
   i=0
   for t in p:
    h=i+(1<<t);S[:,:,t]+=(v[:,:,h]-v[:,:,i])/24;i=h
  assert np.allclose(S.sum(-1),d);s=S[:,:,2]-S[:,:,1];high,low,hi,lo=[],[],[],[]
  for t in (0,1):
   m=np.arange(len(y));sg=np.sign(d[:,1-t]);win=1+(sg>0).astype(int);lose=3-win;h=sg*S[m,t,win];l=sg*S[m,t,lose];assert np.allclose(h-l,s[:,t]*abs(sg));high.append(h);low.append(l);hi.append(tv[m,win]*abs(sg));lo.append(tv[m,lose]*abs(sg))
  high,low,hi,lo=[np.mean(q,axis=0)for q in (high,low,hi,lo)];gap=(d*np.sign(d[:,::-1])).mean(1);g.append(high-low);boot(tag,'signed_consistency',np.sign(d[:,0]*d[:,1]));boot(tag,'ties',(d==0).mean(1));boot(tag,'orientation_free',s.mean(1))
  for name,x in [('gap',gap),('better',high),('weaker',low),('diff',high-low),('tvbetter',hi),('tvweaker',lo)]:boot(tag,name,x)
  for name,x,w in [('better_share',100*high,gap),('weak_share',100*low,gap)]:boot(tag,name,x,w)
  diff=boot(tag,'better_norm',high,hi)-boot(tag,'weaker_norm',low,lo);r=[k+1,tag,'normdiff',high.sum()/hi.sum()-low.sum()/lo.sum(),*np.percentile(diff,[2.5,97.5]),'', ''];print(r);R.append(r)
 boot('interaction','diff',g[0]-g[1])
with open('cross817.csv','w',newline='')as f:csv.writer(f).writerows(R)
