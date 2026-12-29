from pathlib import Path
import numpy as np,hashlib,csv
rows=[['split','group','n','pairs','var','mean','lo','hi']]
for k in range(2):
 f=np.load(f'p787b{k}.npz');z=np.load(f'p785{k}.npz');assert str(f['code'])==hashlib.sha256(Path('p787b.py').read_bytes()).hexdigest();assert all(np.array_equal(f[s],z[s])for s in ['ids','ap','p','src','proof','y']);print('audit',k,max(f['checks']));assert max(f['checks'])<2e-5
 y=f['y'].repeat(2);n=len(np.unique(y));idx=np.random.default_rng(42).integers(n,size=(10000,n));d=f['detail'];assert np.all(d[:,1,0]<=d[:,0,0]);assert np.allclose(d[:,0,1],z['detail'][:,2],atol=1e-6)
 assert np.allclose(d[:,0,11],np.load(f'p787{k}.npz')['detail'][:,0,1]-d[:,0,1],atol=1e-6)
 assert np.allclose(d[:,0,12],z['detail'][:,0],atol=1e-6)
 gain=d[:,0,10].reshape(n,40).mean(1)*100
 print('within word oracle AP200',gain.mean(),np.percentile(gain[idx].mean(1),[2.5,97.5]));rows.append([k+1,'all',len(y),0,'oracle_gain_200',gain.mean(),*np.percentile(gain[idx].mean(1),[2.5,97.5])])
 for j,tag in enumerate(['all','close']):
  a=d[:,j];print(k+1,tag,len(a),a[:,0].sum(),(a[:,0]>0).sum());
  for name,x,b in [('dot',a[:,2],a[:,0]),('cos',a[:,3],a[:,0]),('tan',a[:,4],a[:,0]),('sham',a[:,5],a[:,0]),('vs_cos',a[:,4]-a[:,3],a[:,0]),('vs_sham',a[:,4]-a[:,5],a[:,0]),('inverted_share',a[:,1],z['detail'][:,1]),('cos_flip',a[:,7],a[:,1]),('tan_flip',a[:,8],a[:,1])]:
   num=np.bincount(y,weights=x);den=np.bincount(y,weights=b);m=num[idx].sum(1);v=den[idx].sum(1);r=[k+1,tag,int((a[:,0]>0).sum()),int(a[:,0].sum()),name,100*num.sum()/den.sum(),*np.percentile(100*m[v>0]/v[v>0],[2.5,97.5])];print(name,np.round(r[5:],3));rows.append(r)
with open('results787.csv','w',newline='')as file:csv.writer(file).writerows(rows)
