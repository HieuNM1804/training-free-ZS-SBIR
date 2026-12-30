from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['ext','group','metric','n','mean','lo','hi','positive_classes']]
for k,n in enumerate((25,21)):
 a,b,c=[np.load(f'p{t}{k}.npz') for t in [908,909,910]];r=np.load(f'../P902/p903{k}.npz')
 for f,t in zip([a,b,c],[908,909,910]):assert str(f['code'])==sha(f'p{t}.py')
 assert str(b['parent'])==sha(f'p908{k}.npz') and str(c['src'])==sha(f'p909{k}.npz') and str(c['base'])==sha(f'../P902/p903{k}.npz')
 y=r['y'];D=c['D'];R=c['moves'];print(k,D.shape,max(c['err']),a['drift'],max(b['err']))
 assert (np.bincount(y)==40).all() and max(c['err'])<2e-5 and max(a['drift'])<1e-5 and max(b['err'])<1e-6 and abs(D[:,k,:4,0]-r['v'][:,0,:4]).max()<2e-5
 draw=np.random.default_rng(42).integers(n,size=(10000,n));ap=100*D[:,k,:,0];names='CLIP DD P376 P902 P908 replacement mean flip P902alt'.split()
 def row(name,x,g='all',mask=y>=0):
  u=np.bincount(y[mask],weights=x[mask],minlength=n);w=np.bincount(y[mask],minlength=n);den=w[draw].sum(1);z=den>0
  if not z.any():return
  line=[k+1,g,name,mask.sum(),x[mask].mean(),*np.percentile(u[draw].sum(1)[z]/den[z],[2.5,97.5]),(u>0).sum()];rows.append(line);print(*line[:4],*np.round(line[4:7],4),line[-1])
 for j,t in enumerate(names):
  row(t,ap[:,j]);
  if j!=4:row('vs_'+t,ap[:,4]-ap[:,j])
 # moves was recorded from topk(200) for both splits, never from topk(N)[:200].
 m=R[:,0];net=R[:,:,0]-R[:,:,1];assert np.array_equal(net,D[:,1,4:8,3]-D[:,1,2:3,3])
 alt=net-(D[:,0,4:8,3]-D[:,0,2:3,3]);print('boundary differences',np.count_nonzero(alt,axis=0),abs(alt).max())
 for j,t in enumerate(('enter','exit')):row(t,m[:,j])
 row('net',m[:,0]-m[:,1]);
 for j,t in [(2,'P376'),(5,'replacement')]:
  for u,name in enumerate(('all','200')):row(name,100*(D[:,u,4,0]-D[:,u,j,0]),t)
  for u,name in [(1,'head'),(2,'tail')]:row(name,100*(D[:,0,4,u]-D[:,0,j,u]),t)
 for g,q in [('hitLow',(m[:,3]<=200)&(ap[:,2]<50)),('first',m[:,3]==1),('late',(m[:,3]>1)&(m[:,3]<=200)),('empty',m[:,3]==201)]:row('vs_P376',ap[:,4]-ap[:,2],g,q)
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
