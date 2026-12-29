from pathlib import Path
import csv,hashlib,numpy as np
R=[['split','effect','mean','lo','hi','pos_classes','leave_one_min','leave_one_max']]
for k in range(2):
 z=np.load(f'p824{k}.npz');b=np.load(f'p816{k}.npz');assert z['code']==hashlib.sha256(Path('p824.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','src','ids','proof'));y=z['y'];n=int(y.max()+1);assert np.array_equal(y,np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));a=z['detail'];o=b['detail'][::2];print('max errors',z['checks'].max(),abs(a[:,0]-o[:,[0,15]].ravel()).max(),abs(a[:,1]-o[:,[4,13]].ravel()).max());assert np.array_equal(a[:,0],o[:,[0,15]].ravel()) and np.array_equal(a[:,1],o[:,[4,13]].ravel());assert z['checks'].max()<1e-5
 base,donor,perm,near,wrong,norm=100*a[:,:6].T
 for name,x in dict(P376=base,donor=donor-base,permuted=perm-base,neighbors=near-base,wrong_class=wrong-base,normalized=norm-base,weight=donor-perm,identity=donor-near,semantic=donor-wrong,scale=donor-norm).items():
  d=x.reshape(n,-1).mean(1);l=(d.sum()-d)/(n-1);r=[k+1,name,d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),l.min(),l.max()];R.append(r);print(k+1,name,np.round(r[2:],4))
 print('rank control avg L1 change',a[:,8].mean(),'word count',a[:,6].mean(),'normalized max individual difference',abs(norm-donor).max())
with open('identity824.csv','w',newline='')as f:csv.writer(f).writerows(R)
