import numpy as np,hashlib,csv
from pathlib import Path
r=[['split','group','name','n','mean','lo','hi']]
for k in range(2):
 z=np.load(f'p812{k}.npz');p=np.load(f'../P767/p767{k}.npz');assert z['code']==hashlib.sha256(Path('p812.py').read_bytes()).hexdigest() and all(np.array_equal(z[u],p[u])for u in ('y','ids','src','proof'));a=z['detail'];y=z['y'];n=int(y.max())+1;ix=np.random.default_rng(42).integers(n,size=(10000,n));print('error',z['checks'].max(),np.abs(p['ap'][:,1]-a[:,:2].flatten()).max());assert np.array_equal(p['ap'][:,1],a[:,:2].flatten());a[:,:6]*=100;better=(a[:,1]>a[:,0]).astype(int);i=np.arange(len(y));s=2*better-1;gap=abs(a[:,0]-a[:,1]);same=a[:,6]==a[:,7];hi=a[i,better];lo=a[i,1-better];mix=a[:,2:6].reshape(-1,2,2);main=(gap[:,None]+(mix[:,:,0]-mix[:,:,1])*s[:,None])/2;win=main[:,0];lose=main[:,1];h=np.load(f'p811{k}.npz');assert np.array_equal(z['detail'][:,6:],h['detail'][:,6:])

 for lab,m in [('all',np.ones(len(y),bool)),('agree',same),('differ',~same)]:
  for key,x,w in [('gap',gap,gap*0+1),('order_share',win*100,gap),('prefix_transfer_share',lose*100,gap),('high',hi,gap*0+1),('low',lo,gap*0+1)]:
   num=np.bincount(y,weights=x*m);den=np.bincount(y,weights=w*m);d=den[ix].sum(1);b=num[ix].sum(1);row=[k+1,lab,key,m.sum(),num.sum()/den.sum(),*np.percentile(b[d>0]/d[d>0],[2.5,97.5])];r.append(row);print(lab,key,row[3],np.round(row[4:],3))
with open('shares812.csv','w',newline='')as f:csv.writer(f).writerows(r)
