from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','test','metric','mean','lo','hi','positive_classes','classes']]
for k in (0,1):
 a=np.load(f'p936{k}.npz');z=np.load(f'p935{k}.npz');b=np.load(f'../P896/p897{k}.npz');y=a['y'];idx=a['idx'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k,a['A'].shape,a['err']);assert np.array_equal(y,b['y']) and np.array_equal(idx,b['idx']) and sha('p936.py')==str(a['code']) and sha(f'p935{k}.npz')==str(a['ref']) and np.array_equal(a['A'][:,0,:6],b['ap'][8]);assert np.max(a['err'])<2e-5
 def emit(tag,name,x,d):
  r=np.bincount(y,x,minlength=C);w=np.bincount(y,d,minlength=C);v=[k+1,tag,name,x.sum()/d.sum(),*np.percentile(r[sel].sum(1)/w[sel].sum(1),[2.5,97.5]),int((r>0).sum()),C];rows.append(v);print(tag,name,np.round(v[3:6],3))
 for name,vals in [('AP',a['A'][:,0].astype(float)*100),('hits',a['hits'].astype(float))]:
  dd,par,rnd=vals[:,6:].T;assert name!='AP' or abs(dd.mean()-vals[:,5].mean())<.01
  for t,x in [('DD',vals[:,5]),('P376',vals[:,3]),('replay',dd),('parity',par),('random',rnd),('random-parity',rnd-par),('DD-random',dd-rnd)]:emit(t,name,x,np.ones(len(y)))
 w=np.load(f'p934{k}.npz')['tops'][:,0].astype(int);c=np.load(f'../P376/{k}.npz')['w'][idx];o=np.load(f'../P302/{k}.npz');diff=lambda u:u[...,::2]-u[...,1::2];v=diff(o['ap'][:,w,y[:,None]].astype(float).mean(0))*(w!=c[:,None]).reshape(len(y),16,2).all(2);d=abs(v).sum(1);dd,par,rnd=(50*(abs(v)+v*np.sign(diff(z['control'])))).sum(-1)
 for t,x in [('DD',dd),('parity',par),('random',rnd),('random-parity',rnd-par)]:emit(t,'DD pairs',x,d)
with open('effects936.csv','w',newline='')as f:csv.writer(f).writerows(rows)
