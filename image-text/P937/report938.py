from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','metric','mean','lo','hi','wins','classes','minloo','maxloo']]
for k in (0,1):
 a=np.load(f'p938{k}.npz');b=np.load(f'p937{k}.npz');c=np.load(f'../P933/p936{k}.npz');y=a['y'];idx=a['idx'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert str(a['code'])==sha('p938.py') and str(a['ref'])==sha(f'p937{k}.npz') and str(b['ref'])==sha(f'../P933/p936{k}.npz') and max(a['err'])<2e-5
 for z in (b,c):assert np.array_equal(y,z['y']) and np.array_equal(idx,z['idx']) and np.array_equal(a['A'][:,0,:6],z['A'][:,0,:6])
 def emit(name,v):
  w=np.bincount(y);r=np.bincount(y,weights=v);loo=(r.sum()-r)/(w.sum()-w);out=[k+1,name,v.mean(),*np.percentile(r[sel].sum(1)/w[sel].sum(1),[2.5,97.5]),sum(r>0),C,loo.min(),loo.max()];rows.append(out);print(k+1,name,np.round(out[2:5],3))
 ap=lambda z:100*z['A'][:,0].T.astype(float)
 fp,fr,sp,sr=ap(a)[6:];A=ap(c)[8]-ap(c)[7];B=fr-fp;C0=sr-sp;D=ap(b)[8]-ap(b)[7];mass=(A+B-C0-D)/2;recipient=(A+C0-B-D)/2
 for name,x in zip(['full_prot_P','full_prot_R','small_all_P','small_all_R','full_all','full_prot','small_all','small_prot','mass','recipient','mass-recipient','interaction'],[fp,fr,sp,sr,A,B,C0,D,mass,recipient,B-C0,A-B-C0+D]):emit(name,x)
 print('err,totals,means',a['err'],a['total'],a['m'][...,2].mean((1,2)),a['m'][...,4].max());assert np.allclose(mass+recipient,A-D)
with open('effects938.csv','w',newline='')as f:csv.writer(f).writerows(rows)
