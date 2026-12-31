from pathlib import Path
import hashlib,numpy as np,json
r=Path('/content/fp80_b32/patchstudy');rows=[]
for j in '12':
 p=r/f'profile49_{j}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest() in (r/'profile49.log').read_text()
 z=np.load(p);x=z['ap'].astype(float);v=x[:,1:];top=v.max(1);w=v==top[:,None];n=w.sum(1);second=np.where(w,-np.inf,v).max(1);runner=v==second[:,None];runner=runner/runner.sum(1,keepdims=True).clip(1)
 ink=z['x'][:,1].astype(float);pt=np.indices((7,7)).reshape(2,-1).T-3;center=(ink@pt)/ink.sum(1,keepdims=True).clip(1.e-12);d0=np.linalg.norm(pt,axis=1);d=np.linalg.norm(pt-center[:,None],axis=2)
 I=np.argmax(v,1);i=np.arange(len(v));R=np.linalg.norm(center,axis=1);keep=(n==1)&(top-x[:,0]>=10)&(ink.sum(1)>0)
 # Matched null uniformly distributed over non-empty patches in the same sketch.
 active=ink>=.001;null=active/active.sum(1,keepdims=True).clip(1);off=R>=1
 for tag,mask in [('all',keep),('off',keep&off),('ink_off',keep&off&active[i,I]),('empty',keep&~active[i,I])]:
  mask=mask&active.any(1);g=np.unique(z['y'][mask],return_inverse=True)[1];k=g.max()+1;W=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=W@np.bincount(g)
  features={'nearer_ink':(d<d0).astype(float),'dist_ink':d,'dist_img':d0,'toward_ink':((center@pt.T)>0).astype(float),'central9':(abs(pt).max(1)<=1).astype(float),'adjacent':(active.astype(float)@(np.max(abs(pt[:,None]-pt[None]),axis=2)==1).astype(float)>0).astype(float)}
  for key,h in features.items():
   q=np.broadcast_to(h,v.shape);best=q[i,I][mask];ref=(q*null).sum(1)[mask];nextbest=(q*runner).sum(1)[mask];ci=np.quantile((W@np.bincount(g,weights=best-ref))/den,[.025,.975]);rows.append([j,tag,int(mask.sum()),key,best.mean(),ref.mean(),nextbest.mean(),*ci])
print('CENTROID'+json.dumps(rows))
