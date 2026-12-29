from pathlib import Path
import hashlib,numpy as np,csv
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[['split','method','metric','avg','lo','hi']]
def show(k,j,tag,x,n):
 idx=np.random.default_rng(42).integers(n,size=(10000,n));d=x.reshape(n,-1).mean(1);v=[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5])];rows.append([k,j,tag,*v]);print(k,j,tag,np.round(v,5))
for k in range(2):
 z=np.load(f'p832{k}.npz');b=np.load(f'../P808/p823{k}.npz');assert z['code']==h('p832.py') and all(np.array_equal(z[t],b[t]) for t in ('y','idx','refsha'));v=z['scores'][:,0].astype(float)*100;n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(40));assert np.array_equal(z['scores'][:,:,:2],b['scores'][:,:,:2]);print('errors',z['checks'],abs(v[:,3]-b['scores'][:,0,2]*100).max(),'hits',z['aux'].mean(0));assert np.isfinite(v).all();print('mAP',v.mean(0));print('P200',z['scores'][:,1].mean(0)*100)
 for j,name in enumerate(['DD','P376','C','noC','cross','perm']):
  show(k+1,name,'map',v[:,j],n)
  if j!=2:show(k+1,name,'C_minus',v[:,2]-v[:,j],n)
 if k:assert np.allclose(r,z['ref'],atol=1e-5);continue
 r=z['ref'];print('refshape',r.shape);f=[]
 for j,name in enumerate(['C','noC','cross','perm']):
  a=r[r[:,1]==j];a=a[a[:,0].argsort()];assert np.array_equal(a[:,0],np.arange(83));f.append(a);show('ref',name,'overlap_gain',(a[:,3]-a[:,2])/32,83);show('ref',name,'hits',a[:,4]/32,83);show('ref',name,'brier',a[:,6]/(32*(32875-32)),83)
 for i,name in enumerate(['noC','cross','perm'],1):show('ref',name,'C_minus_candidates',(f[0][:,4]-f[i][:,4])/32,83)
with open('results832.csv','w',newline='')as f:csv.writer(f).writerows(rows)
