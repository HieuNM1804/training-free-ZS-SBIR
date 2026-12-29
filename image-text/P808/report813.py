from pathlib import Path
import numpy as np,hashlib,csv
rows=[['split','method','map','p200','d376','lo','hi','dDD','lo','hi','dshuffle','lo','hi','same32','d_same','lo','hi','top1_agree','top1_new','gain','loss']]
names=['DD','P376','robust','shuffle','absolute','reverse','raw']
for k in (0,1):
 z=np.load(f'p813{k}.npz');b=np.load(f'../P797/p802{k}.npz');assert str(z['code'])==hashlib.sha256(Path('p813.py').read_bytes()).hexdigest();assert all(np.array_equal(z[u],b[u])for u in ('y','src','ids','proof'));e=abs(z['ap'][:,:2]-b['ap'][:,:2]).max();ch=z['checks'];print('ap error, residual, invariance',e,ch[:,-2:].max(0));assert e<1e-5 and ch[:,-2:].max()<2e-5
 y=z['y'];n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(20));v=z['ap'].astype(float)*100;h=z['p']*100;idx=np.random.default_rng(42).integers(n,size=(10000,n));tops=ch[:,:-2].astype(int).reshape(-1,2,7,32);share=(tops[:,0,:,:,None]==tops[:,1,:,None,:]).sum((2,3));agree=(tops[:,0,:,0]==tops[:,1,:,0]);print('pairs',len(y),'mean mAP and paired CIs');assert np.array_equal(tops[:,:,1,0],np.load('p811%d.npz'%k)['detail'][:,6:8])
 def stat(x):
  d=x.reshape(n,-1).mean(1);return [d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5])]
 for j,name in enumerate(names):
  d=v[:,j]-v[:,1];r=[k+1,name,v[:,j].mean(),h[:,j].mean(),*stat(d),*stat(v[:,j]-v[:,0]),*stat(v[:,j]-v[:,3]),share[:,j].mean(),*stat(share[:,j]-share[:,1]),agree[:,j].sum(),(tops[:,:,j,0]!=tops[:,:,1,0]).sum(),sum(d>0),sum(d<0)];rows.append(r);print(name,np.round(r[2:],3))
with open('results813.csv','w',newline='')as f:csv.writer(f).writerows(rows)
