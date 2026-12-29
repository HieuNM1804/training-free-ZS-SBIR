from pathlib import Path
import numpy as np,hashlib,csv
R=[['split','name','mAP','p200','d376','lo','hi','dDD','lo','hi','dP820','lo','hi','dperm','lo','hi','dother','lo','hi','pos_classes','loo_min','loo_max']]
for k in (0,1):
 z=np.load(f'p823{k}.npz');b=np.load(f'../P630/d630{k}.npz');assert z['code']==hashlib.sha256(Path('p823.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','idx'));print('err',z['checks'],abs(z['scores'][:,:,:2]-b['scores'][:,:,:2]).max(),z['refsha'],z['statsha']);assert abs(z['scores'][:,:2,:2]-b['scores'][:,:2,:2]).max()<1e-5;v=z['scores'][:,0].astype(float)*100;y=z['y'];n=int(y.max())+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));orig=np.load(f'p820{k}.npz');assert np.array_equal(z['scores'][:,:,4],orig['scores'][:,:,2]);assert np.array_equal(z['scores'][:,:,:2],orig['scores'][:,:,:2])
 def stat(x,ix=idx):
  d=x.reshape(ix.shape[1],-1).mean(1);return [d.mean(),*np.percentile(d[ix].mean(1),[2.5,97.5])]
 for j,name in enumerate(['DD','P376','proposed','cross','P820','perm']):
  d=(v[:,j]-v[:,1]).reshape(n,-1).mean(1);loo=(d.sum()-d)/(n-1);e=[]
  row=[k+1,name,v[:,j].mean(),100*z['scores'][:,1,j].mean(),*[u for i in (1,0,4,5,3)for u in stat(v[:,j]-v[:,i])],(d>0).sum(),loo.min(),loo.max(),*e];R.append(row);print(k+1,name,np.round(row[2:7],4))
with open('results823.csv','w',newline='')as f:csv.writer(f).writerows(R)
