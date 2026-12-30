from pathlib import Path as P
import numpy as np,csv,hashlib,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];summary=[];keep=True
for k,C in enumerate((25,21)):
 a=np.load(f'p1015b{k}.npz');f=f'../P930/p931b{k}.npz';b=np.load(f);y=a['y'];n=np.bincount(y);o=a['out'].astype(float)
 assert len(n)==C and all(n==40) and sha('p1015b.py')==str(a['code']) and sha(f)==str(a['ref']) and all(np.array_equal(a[i],b[i])for i in ('y','idx')) and np.max(abs(o[:,k,:2,0]-b['ap'][:,[3,5]]))<1e-5
 sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k,'elapsed',a['elapsed'],'max error',max(a['err']))
 for j,key in enumerate(['all','200']):
  X=o[:,j,:,0];base=X[:,0];heads=X[:,2:];best=np.maximum(base,heads.max(1));rnd=heads.mean(1);values=[base,X[:,1],rnd,best,best-base,best-rnd,*heads.T];names=['P376','DD','random','oracle','gain','vs_random',*[f'h{i}'for i in range(12)]]
  for name,v in zip(names,values):
   z=np.bincount(y,100*v);lo,hi=np.percentile(z[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,key,name,v.mean()*100,lo,hi])
  print(k,key,np.round(np.mean(values[:6],1)*100,4),np.round(rows[-14][-2:],4))
  if k==j:
   keep &= best.mean()>=.8
   summary.append(f'|Ext-{k+1} @{key}|{100*base.mean():.4f}|{100*X[:,1].mean():.4f}|{100*rnd.mean():.4f}|{100*best.mean():.4f}|{100*(best-base).mean():.4f} [{rows[-14][-2]:.3f}, {rows[-14][-1]:.3f}]|{float(a["elapsed"]):.2f}|')
with P('effects1015.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['split','cut','metric','mean','lower','upper']);w.writerows(rows)
print('PASS',keep);P('table.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
