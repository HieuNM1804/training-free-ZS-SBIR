from pathlib import Path
import numpy as np,hashlib,csv
R=[['split','name','mAP','p200','d376','lo','hi','dDD','lo','hi','dscalar','lo','hi','dperm','lo','hi','dother','lo','hi','pos_classes','loo_min','loo_max','ref_new','ref_overlap_change','ref_lo','ref_hi']]
for k in (0,1):
 z=np.load(f'p820{k}.npz');b=np.load(f'../P630/d630{k}.npz');assert z['code']==hashlib.sha256(Path('p820.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','idx'));print('err',z['checks'],abs(z['scores'][:,:,:2]-b['scores'][:,:,:2]).max(),z['refsha'],z['statsha']);assert abs(z['scores'][:,:2,:2]-b['scores'][:,:2,:2]).max()<1e-5;v=z['scores'][:,0].astype(float)*100;y=z['y'];n=int(y.max())+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));rr=np.random.default_rng(42).integers(83,size=(10000,83));f=z['refs'];assert len(f)==332
 def stat(x,ix=idx):
  d=x.reshape(ix.shape[1],-1).mean(1);return [d.mean(),*np.percentile(d[ix].mean(1),[2.5,97.5])]
 for j,name in enumerate(['DD','P376','proposed','cross','scalar','perm']):
  d=(v[:,j]-v[:,1]).reshape(n,-1).mean(1);loo=(d.sum()-d)/(n-1);e=[]
  if j>=2:
   h=f[f[:,1]==j-2];h=h[h[:,0].argsort()];assert np.array_equal(h[:,0],np.arange(83));e=[h[:,4].mean()/32,*stat((h[:,3]-h[:,2])/32,rr)]
  row=[k+1,name,v[:,j].mean(),100*z['scores'][:,1,j].mean(),*[u for i in (1,0,4,5,3)for u in stat(v[:,j]-v[:,i])],(d>0).sum(),loo.min(),loo.max(),*e];R.append(row);print(k+1,name,np.round(row[2:],4))
with open('results820.csv','w',newline='')as f:csv.writer(f).writerows(R)
