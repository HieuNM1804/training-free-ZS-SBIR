from audit import *
rows=[['ext','readout','event','mean','lo','hi','wins','classes','up','down']];gate=[]
for k in range(2):
 z=np.load(A/f'p711{k}.npz');old=A.parent/'P698';p=np.load(old/f'p705{k}.npz');t=np.load(old/f'p700{k}.npz');y=z['y'];n=len(y);w=p['w'];x=z['v'];ix=x[:,0].astype(int);f=x[:,1].astype(int);assert np.array_equal(y,t['y']) and np.array_equal(z['idx'],p['idx']) and np.array_equal(np.sort(ix*2+f),np.arange(2*n)) and np.isfinite(x).all();x=x[np.argsort(2*ix+f)].reshape(n,2,9);gain=x[:,:,7];dd=x[:,:,3];assert np.array_equal((w[:,None,:]==x[:,:,2,None]).any(2),dd<=32)
 with open(A/'results710.csv',encoding='utf-8-sig') as file:prev={r['event']:float(r['mean']) for r in csv.DictReader(file) if r['ext']==str(k+1) and r['gallery']=='halves'}
 assert abs((gain*(dd<=32)).mean()-prev['weighted'])<1e-8 and abs(100*(dd<=32).mean()-prev['coverage'])<1.e-9
 for h,tag in enumerate(['DD','P376','native','FP']):
  r=x[:,:,3+h];near=(r>32)&(r<=512);far=r>512;left=gain*near;right=gain*far;assert np.allclose(gain*(r<=32)+left+right,gain)
  for label,v in [('all',gain),('coverage',100*(r<=32)),('depth512',100*(r<=512)),('first',gain*(r<=32)),('middle',left),('deep',right),('middle-deep',left-right),('net32',gain*((r<=32).astype(int)-(dd<=32)))]:
   b=[k+1,tag,label,*ci(v.mean(1),y)];rows.append(b)
   if h==0 or label in ['first','net32']:print(k+1,tag,label,np.round(b[3:6],5))
   if h==0 and label=='middle-deep':gate.append(b[4]>0)
print('gate',gate);table(A/'results711.csv',rows)
