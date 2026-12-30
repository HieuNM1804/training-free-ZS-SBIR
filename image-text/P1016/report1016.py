from pathlib import Path as P
import numpy as np,csv,hashlib,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];summary=[];keep=True
for k,C in enumerate((25,21)):
 a=np.load(f'p1016b{k}.npz');f=f'../P930/p931b{k}.npz';b=np.load(f);y=a['y'];n=np.bincount(y);o=a['out'].astype(float)
 assert len(n)==C and all(n==40) and sha('p1016b.py')==str(a['code']) and sha(f)==str(a['ref']) and all(np.array_equal(a[i],b[i])for i in ('y','idx')) and np.max(abs(o[:,k,:2,0]-b['ap'][:,[3,5]]))<1e-5
 sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k,'elapsed',a['elapsed'],'max error',max(a['err']))
 for j,key in enumerate(['all','200']):
  X=o[:,j,:,0];base=X[:,0];heads=X[:,2:];best=np.maximum(base,heads.max(1));rnd=heads.mean(1)
  assert np.max(abs(heads[:,[0,7]]-X[:,:2]))<.005
  effects=[heads[:,np.arange(8)&i>0].mean(1)-heads[:,np.arange(8)&i==0].mean(1)for i in (1,2,4)]
  values=[base,X[:,1],rnd,best,best-base,best-rnd,*effects,*heads.T];names=['P376','DD','uniform','oracle','gain','vs_random','mass','repeat','other',*[f's{i}'for i in range(8)]]
  for name,v in zip(names,values):
   z=np.bincount(y,100*v);lo,hi=np.percentile(z[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,key,name,v.mean()*100,lo,hi])
  print(k,key,np.round(np.mean(values[:6],1)*100,4),np.round(rows[-13][-2:],4))
  if k==j:
   print("factors",rows[-11:-8]);keep &= best.mean()>=.8 and rows[-10][-2]>0
   summary.append(f'|Ext-{k+1} @{key}|{100*base.mean():.4f}|{100*X[:,1].mean():.4f}|{100*rnd.mean():.4f}|{100*best.mean():.4f}|{100*(best-base).mean():.4f} [{rows[-13][-2]:.3f}, {rows[-13][-1]:.3f}]|{float(a["elapsed"]):.2f}|')
with P('effects1016.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['split','cut','metric','mean','lower','upper']);w.writerows(rows)
print('PASS',keep);P('table.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
