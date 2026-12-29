from pathlib import Path
import hashlib,numpy as np,csv
rows=[['split','measure','variant','comparison','n','mean','baseline','delta','low','high','positive_classes']]
def effect(k,case,x,g,i,j,names):
 z=100*x.astype(float);d=z[:,i]-z[:,j];_,b=np.unique(g,return_inverse=True);u=np.bincount(b,weights=d);v=np.bincount(b);a=np.random.default_rng(42).integers(len(u),size=(10000,len(u)));ci=np.percentile(u[a].sum(1)/v[a].sum(1),[2.5,97.5]);rows.append([k,case,names[i],names[j],len(z),z[:,i].mean(),z[:,j].mean(),d.mean(),*ci,int((u>0).sum())]);print(*rows[-1][:5],np.round(rows[-1][5:],4))
for k in range(2):
 f=np.load(f'p845{k}.npz');o=np.load(f'../P630/d630{k}.npz');a=f['scores'];b=f['aux'];y=f['y'];idx=f['idx'];s=np.load(f'../P376/{k}.npz');print('max error',f['checks'],np.abs(a[:,:,:4]-o['scores']).max(),abs(b[:,0]-1).max(),b[:,1].min(),'TV',b[:,2].mean(0))
 assert f['code'].item()==hashlib.sha256(Path('p845.py').read_bytes()).hexdigest() and np.array_equal(y,o['y']) and np.array_equal(idx,o['idx']) and np.array_equal(y,s['y'][idx]) and np.allclose(a[:,:,:4],o['scores'],atol=1e-6,rtol=0) and f['checks'].max()<2e-5 and abs(b[:,0]-1).max()<2e-5 and b[:,1].min()>=0
 names=['DD','P376','CLIP','FP','paired','independent','shift'];miss=s['ranks'][idx,2]>32
 for j in [0,1,2,3,5,6]:effect(k+1,'AP',a[:,0],y,4,j,names)
 effect(k+1,'miss',a[miss,0],y[miss],4,1,names);effect(k+1,'P200',a[:,1],y,4,1,names)
 x=f['ref'];assert x.shape==(83,4)
 if not k:
  prior=x.copy()
  for j in [0,2,3]:effect('ref','mass',x,np.arange(83),1,j,['P376','paired','independent','shift'])
 else:print('ref max',abs(x-prior).max())
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
