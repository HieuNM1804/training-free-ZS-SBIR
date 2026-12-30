from pathlib import Path as P
import csv,numpy as np,json,hashlib,itertools
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','case','metric','mean','lo','hi','classes_up']]
for k in (0,1):
 a=np.load(f'p990b{k}.npz');r=np.load(f'../P989/p989{k}.npz');b=np.load(f'../P961/p961{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));R=a['R'].transpose(2,0,1,3);D=R[7]-R[0];q=D[::-1]>0
 assert a['code']==sha('p990b.py') and a['ref']==sha(f'../P989/p989{k}.npz') and all(np.array_equal(a[i],r[i]) for i in ('y','idx')) and a['check']<1e-8 and a['err']<1e-7
 print('checks',k,a['check'],a['err'],a['elapsed'],a['peak'],a['bounds'][:,2].sum(),a['bounds'][:,0].min(),a['bounds'][:,1].max(),a['ap'].mean(0),abs(a['ap'][:,:2]-b['ap'][:,[2,0]]).max(0))
 paths=[]
 for perm in itertools.permutations(range(3)):
  t=0;X=np.zeros((3,*D.shape))
  for i in perm:
   u=t+(1<<i);X[i]=R[u]-R[t];t=u
  assert np.max(abs(X.sum(0)-D))<1e-10;paths.append(X)
 M=np.mean(paths,axis=0);assert np.max(abs(M.sum(0)-D))<1e-10
 for name,mask in [('rise',q),('all',np.ones_like(q))]:
  def emit(label,x,w=None):
   B=lambda u:np.bincount(y,u,minlength=C);v=B(x)*100;d=B(w if w is not None else np.ones(len(y)));h=d[sel].sum(1);vals=v[sel].sum(1)/h;row=[k+1,name,label,v.sum()/d.sum(),*np.percentile(vals,[2.5,97.5]),sum(v>0)];rows.append(row);print(*row[:3],np.round(row[3:],4))
  f=lambda t:(mask*t).sum(-1).mean(0);e,s,p=map(f,M);emit('net',f(D));emit('metric',e);emit('sketch',s);emit('photo',p);emit('first',f(R[1]-R[0]));emit('last',f(R[7]-R[6]));emit('vs_sketch',e-s);emit('vs_photo',e-p)
  if name=='rise':emit('share',e,f(D))
 np.savez_compressed(f'audit990{k}.npz',idx=a['idx'],y=y,parts=M,sel=q)
with open('effects990.csv','w',newline='')as f:csv.writer(f).writerows(rows)
