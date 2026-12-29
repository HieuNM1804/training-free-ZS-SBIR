from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','class','method','n','shift','mae','mae_delta','mae_lo','mae_hi','auc','dAP','lo','hi']]
for k in (0,1):
 f=np.load(f'p863{k}.npz');r=np.load(f'../P861/p862{k}.npz');z=np.load(f'../P376/{k}.npz');names=np.load(f'../P857/p857{k}.npz')['classes'];assert f['code']==hashlib.sha256(Path('p863.py').read_bytes()).hexdigest();assert all(np.array_equal(f[h],r[h]) for h in ['idx','grp','y'])
 y=f['y'];g=f['grp'];d=f['d'];b=f['b'];a=f['ap'].astype(float)*100;v=f['extra'].astype(float);m=names[y]==['parrot','window'][k];err=abs(a[:,0]-100*z['scores'][f['idx'],k,2].astype(float)).max();print(k,len(y),err,abs(a[:,:5]-100*r['ap'].astype(float)).max());assert err<.01 and np.max(f['err'])<.00001
 for c in np.unique(y):
  j=y==c;_,gg=np.unique(g[j],return_inverse=True);n=np.bincount(gg);ix=np.random.default_rng(42).integers(len(n),size=(10000,len(n)));den=n[ix].sum(1)
  def ci(x):
   u=np.bincount(gg,weights=x[j]);return [x[j].mean(),*np.percentile(u[ix].sum(1)/den,[2.5,97.5])]
  for key,e,h in [('prompt',d*0,1),('label_control',b,3),('uniform',v[:,0],5),('cls',v[:,1],6),('shift',v[:,2],7)]:
   x=d-e;auc=.5+.5*np.sign(x[m,None]-x[~m]).mean();row=[k+1,names[c],key,int(j.sum()),e[j].mean(),np.abs(e-b)[j].mean(),*ci(abs(e-b)-abs(b)),auc,*ci(a[:,h]-a[:,0])];rows.append(row);print(*row[1:3],np.round(row[4:],4))
with open('results.csv','w',newline='')as t:csv.writer(t).writerows(rows)
