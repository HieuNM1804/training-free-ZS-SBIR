from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','subset','metric','n','mean','lo','hi','wins','C']]
for k in (0,1):
 a=np.load(f'p948{k}.npz');b=np.load(f'p948c{k}.npz');z=np.load(f'../P865/p865b{k}.npz');r=np.load(f'../P376/{k}.npz');g=np.load(f'../P940/p940b{k}.npz');ix=a['idx'];y=a['y'];w=a['W'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C))
 assert str(a['code'])==sha('p948.py') and str(b['code'])==sha('p948c.py') and str(b['ref'])==sha(f'p948{k}.npz') and str(a['ref'])==sha(f'p947b{k}.npz') and all(np.array_equal(a[t],b[t])for t in ('y','idx','group','W')) and np.array_equal(ix,g['idx']) and np.array_equal(y,z['y'][ix]) and max(a['err'])<2e-5 and max(b['err'])<2e-5
 diff=lambda t:t[...,::2]-t[...,1::2]
 A=a['A'].astype(float)*100;L=A[:,:,1:17];R=A[:,:,17:];D=L-R;V=diff(b['single'].astype(float)).transpose(1,0,2);gaps=diff(g['own'].astype(float));near=abs(gaps[:,0])*90<=.1;good=(w!=r['w'][ix,None]).reshape(len(y),16,2).all(-1);hard=z['ap'][ix].max(1)<.5;print(k+1,np.bincount(a['group']),b['unique'])
 for name,f in [('near',good&near),('hard',good&near&hard[:,None]),('far',good&~near)]:
  def emit(key,v,d):
   B=lambda x:np.bincount(y,x,minlength=C)
   t,u=B(v),B(d);row=[k+1,name,key,f.sum(),t.sum()/u.sum(),*np.percentile(t[sel].sum(1)/u[sel].sum(1),[2.5,97.5]),sum(t>0),C];rows.append(row);print(*row[:4],np.round(row[4:7],3))
  def win(key,x):emit(key,(x*f[:,None]).sum((1,2)),(abs(D)*f[:,None]).sum((1,2)))
  v=np.sign(V[:,::-1]);dd=np.sign(gaps[:,0,None]);
  for key,x in [('opposite',v),('DD',dd),('same',np.sign(V)),('context-transfer',np.sign(D[:,::-1]))]:win(key,50*(abs(D)+D*x))
  win('opposite-DD',50*D*(v-dd));emit('oracle-one',np.maximum(0,(np.maximum(L,R)-A[:,:,:1])*f[:,None]).max(2).mean(1),np.ones(len(y)))
with open('effects948.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)
