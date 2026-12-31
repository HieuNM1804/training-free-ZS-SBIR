from pathlib import Path as P
import numpy as np,csv
D=P(__file__).resolve().parent;rows=[]
for i in [1,2]:
 a=np.load(D.parent/f'P1117/{i}_photo_only.npz');s=a['prediction'];I=(s==s[:,0,None]).all(1);y=a['truth'][I];r=s[I,0];assert np.all(y!=r);assert len(y)==[44,53][i-1]
 b=np.load(D.parent/f'P1095/words{i}.npz');c=np.load(D.parent/f'P1111/words{i}.npz');assert b['err'].max()<2e-6
 for k in ['idx','src']:np.testing.assert_array_equal(b[k],c[k])
 j=np.array([np.flatnonzero(b['idx']==x).item()for x in a['idx'][I]]);np.testing.assert_array_equal(y,c['y'][j]);n=len(y);R=np.arange(n);B=100-b['auc'].mean(0,dtype=float)[j,:,:4];C=B.shape[1];alt=(np.arange(C)!=r[:,None])&(np.arange(C)!=y[:,None]);H=B[R,r];X=B[alt].reshape(n,C-2,4)
 assert np.isfinite(B).all();E=np.bincount(y)[y]>1;rng=np.random.default_rng(42);sim=np.zeros((10000,4))
 for u in np.unique(y[E]):
  L=R[y==u];T=rng.random((10000,len(L))).argsort(1);sim+=B[L[None,:],r[L][T]].sum(1)
 sim/=E.sum();O=H[E].mean(0)
 for k,name in enumerate(['CLIP','FP','AR','P376']):
  row=[i,name,n,H[:,k].mean(),X[:,:,k].mean(),(H[:,k]>X[:,:,k].max(1)).sum(),E.sum(),O[k],sim[:,k].mean(),O[k]-sim[:,k].mean(),(1+(sim[:,k]>=O[k]-1e-8).sum())/10001];rows.append(row);print(*row[:3],np.round(row[3:],4))
 np.savez_compressed(D/f'probe{i}.npz',idx=b['idx'][j],truth=y,rival=r,win=H,others=X.mean(1),eligible=E,permutations=sim)
with (D/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split mode n wrong_win alt_win strongest eligible observed shuffled excess_pp p'.split());w.writerows(rows)
