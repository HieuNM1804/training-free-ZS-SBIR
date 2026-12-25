"""Kaggle only. Analyze scores already committed by the evaluator. No score changes."""
from pathlib import Path
import json,numpy as np,hashlib,torch
from experiments.one_sketch.evaluate import ext1_paths,data
from experiments.one_sketch.path_pairs import links
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path('/kaggle/working/visual166');N=14179;G=17100
names=sorted(data.UNSEEN_CLASSES['sketchy_1']);photos,paths=ext1_paths(names,True)
classes=np.array([names.index(p.parent.name)for p in paths]);src=np.array(links(photos,paths));gallery=np.array([names.index(p.parent.name)for p in photos]);assert (classes==gallery[src]).all()
files=[];ap=np.empty((N,4));hashes=[]
for gpu in (0,1):
 d=root/str(gpu)/'image';p=d/'scored166.f32';m=len(paths[gpu::2]);assert p.stat().st_size==4*4*m*G
 M=np.memmap(p,dtype=np.float32,mode='r',shape=(m,4,G));files.append(M)
 with np.load(d/'full/paired.npz')as z:
  v=z['path_data'];assert v.shape==(m,4,32);np.testing.assert_array_equal(classes[gpu::2],z['class_ids']);assert z['modes'][[0,21,1,4]].tolist()==['CLIP','NP','FP','Psham'];ap[gpu::2]=z['ap_all'][:,[0,21,1,4]]
  for i in range(m):
   for k in range(4):assert sha(M[i,k].tobytes())==v[i,k].tobytes().hex()
  hashes.append(sha(v.tobytes()))
print('verified',N,hashes,flush=True)
means=np.zeros((25,4,G));source={}
def row(i):return files[i%2][i//2]
for i,(c,s) in enumerate(zip(classes,src)):
 means[c]+=row(i);source.setdefault(s,[]).append(i)
cnt=np.bincount(classes);means/=cnt[:,None,None];total=means.sum(0)
assert len(source)==2500 and np.isfinite(means).all()
Ghat=np.stack([total-means[c]for c in range(25)])
result=np.zeros((25,2,4,2,17));mae=0
for i in range(N):
 c=classes[i];ids=source[src[i]];assert i in ids
 v=row(i);u=torch.from_numpy(v.copy());kd=((u+1)*.5).clamp(torch.finfo(u.dtype).eps,1.)
 order=kd.topk(G,dim=1,sorted=True).indices.numpy();kd=kd.numpy();rel=gallery==c
 for k,o in enumerate(order):
  r=np.where(rel[o])[0]+1;R=len(r);n=r-np.arange(1,R+1);mae=max(mae,abs((1.-n/r).mean()-ap[i,k]));nz=n>0;w=n[nz]/(R*r[nz]);p=o[r[nz]-1];y=o[~rel[o]]
  for a in (0,1):
   m=y[np.random.default_rng([42+a,i,k]).integers(n[nz])];b=gallery[m];assert (b!=c).all()
   raw=v[:,p].astype(float)-v[:,m];e=(cnt[c]*(means[c][:,p]-means[c][:,m])-sum(row(j)[:,p].astype(float)-row(j)[:,m] for j in ids))/(cnt[c]-len(ids))
   f=(Ghat[c][:,p]-Ghat[c][:,m]-(means[b,:,p]-means[b,:,m]).T)/23
   err=kd[k,p]<kd[k,m];assert (kd[k,p]<=kd[k,m]).all()
   fixed=err&(kd[2,p]>kd[2,m]);common=err&(kd[0,p]<kd[0,m]);flip=err&(raw[k]-f[k]>0);ok=err&(e[k]>0)
   X=np.stack([np.ones_like(w),~err,flip,ok,raw[k],f[k],e[k],fixed,fixed*(raw[2]-raw[0]),fixed*(f[2]-f[0]),common,common*flip,common*ok,flip&ok,err&(kd[0,p]>kd[0,m]),fixed*(e[2]-e[0]),err&(e[k]-f[k]>0)])
   result[c,a,k]=result[c,a,k]+np.stack([X@w,X@(w*(r[nz]>1000))])
 if i%500==0:print(i,mae,flush=True)
assert mae<2.e-6,mae
np.savez_compressed(root/'facts166.npz',data=result,n=cnt,ap=ap.mean(0),max_error=mae)
print('complete',mae,flush=True)
