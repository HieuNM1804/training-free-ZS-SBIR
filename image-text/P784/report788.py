from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','group','n','stat','errors','correct','delta','lo','hi']]
for k in range(2):
 z=np.load(f'p788{k}.npz');f=np.load(f'p785{k}.npz');assert all(np.array_equal(f[s],z[s]) for s in ['src','ids','proof','y','ap','p']);assert str(z['code'])==hashlib.sha256(Path('p788.py').read_bytes()).hexdigest();d=z['detail'];assert np.allclose(d[:,0,0],f['detail'][:,1]-f['detail'][:,2],atol=1e-7);assert np.allclose(d[:,:,3:7].sum(2),d[:,:,0]);assert np.allclose(d[:,:,10:13].sum(2),d[:,:,13],atol=2e-6);assert z['checks'].max()<2e-5
 y=z['y'].repeat(2);n=len(np.unique(y));idx=np.random.default_rng(42).integers(0,n,(10000,n));hit=z['p']>0
 for name,mask in [('partial',hit&(z['ap']<.5)),('good',hit&(z['ap']>=.5)),('all',hit)]:
  x=(d*mask[:,None,None]).reshape(n,40,2,14).sum(1);s=np.concatenate([x.sum(0,keepdims=True),x[idx].sum(1)]);rat=s[:,:,1:]/s[:,:,:1];rat[:,:,:9]*=100
  for i,m in enumerate('Spos Ppos both Sonly Ponly neither zeroS zeroP zeroR S P R margin'.split()):
   a,b=rat[:,:,i].T;delta=a-b;row=[k+1,name,mask.sum(),m,a[0],b[0],delta[0],*np.nanpercentile(delta[1:],[2.5,97.5])];out.append(row)
   if name=='partial' or (name=='all' and i in (6,7,8)):print(k+1,name,m,np.round(row[4:],3))
with open('results788.csv','w',newline='') as fp:csv.writer(fp).writerows(out)
