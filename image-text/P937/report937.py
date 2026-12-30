from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','test','metric','mean','lo','hi','positive_classes','classes']]
for k in (0,1):
 a=np.load(f'p937{k}.npz');z=np.load(f'../P933/p936{k}.npz');b=np.load(f'../P896/p897{k}.npz');y=a['y'];idx=a['idx'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));print(k,a['A'].shape,a['err']);assert np.array_equal(y,b['y']) and np.array_equal(idx,b['idx']) and sha('p937.py')==str(a['code']) and sha(f'../P933/p936{k}.npz')==str(a['ref']) and np.array_equal(a['A'][:,0,:6],b['ap'][8]);assert np.max(a['err'])<2e-5
 def emit(tag,name,x,d):
  r=np.bincount(y,x,minlength=C);w=np.bincount(y,d,minlength=C);v=[k+1,tag,name,x.sum()/d.sum(),*np.percentile(r[sel].sum(1)/w[sel].sum(1),[2.5,97.5]),int((r>0).sum()),C];rows.append(v);print(tag,name,np.round(v[3:6],3))
 for name,vals in [('AP',a['A'][:,0].astype(float)*100),('hits',a['hits'].astype(float))]:
  dd,par,rnd=vals[:,6:].T;assert name!='AP' or abs(dd.mean()-vals[:,5].mean())<.01
  for t,x in [('DD',vals[:,5]),('P376',vals[:,3]),('replay',dd),('parity',par),('random',rnd),('random-parity',rnd-par),('DD-random',dd-rnd)]:emit(t,name,x,np.ones(len(y)))
 hard=np.load(f'../P865/p865b{k}.npz')['ap'][idx].max(1)<.5
 dd,par,rnd=100*a['A'][:,0,6:].T;emit('random-parity','AP-hard',(rnd-par)*hard,hard);m=a['m'];print('cost',a['total'],a['duration'],a['gpu'],a['torch']);print('mass raw',m[0,:,:,:2].mean((0,1)),'deleted',m[1:,:,:,2].mean((1,2)), 'maxerr', m[...,4].max());assert np.max(np.abs(m[1,:,0,2]-m[2,:,0,2]))<1e-5
 for j in range(11):emit('mass-parity-random',f'block{j+1}',m[1,:,j,2]-m[2,:,j,2],np.ones(len(y)))
with open('effects937.csv','w',newline='')as f:csv.writer(f).writerows(rows)
