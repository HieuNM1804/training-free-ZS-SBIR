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
source={};cnt=np.bincount(classes)
def row(i):return files[i%2][i//2]
for i,s in enumerate(src):source.setdefault(s,[]).append(i)
assert len(source)==2500
classrows=[np.flatnonzero(classes==j) for j in range(25)]
one=np.eye(25)[gallery];tot=one.sum(0);mae=0
Z=np.zeros((25,2,2,4,15))
for i in range(N):
 c=classes[i];siblings=[j for j in source[src[i]] if j!=i]
 if not siblings:continue
 def score(j):return ((torch.from_numpy(row(j).copy())+1)*.5).clamp(torch.finfo(torch.float32).eps,1.).numpy()
 kd=score(i);k=3;o=torch.from_numpy(kd[k]).topk(G,sorted=True).indices.numpy();rel=gallery==c
 r=np.where(rel[o])[0]+1;R=len(r);n=r-np.arange(1,R+1);mae=max(mae,abs((1-n/r).mean()-ap[i,k]));nz=n>0;w=n[nz]/(R*r[nz]);p=o[r[nz]-1];y=o[~rel[o]]
 for a in (0,1):
  m=y[np.random.default_rng([42+a,i,k]).integers(n[nz])];b=gallery[m];assert (b!=c).all()
  j=int(np.random.default_rng([42+a,i,k,167]).choice(siblings));ss=score(j)
  E=(kd[:,p]<kd[:,m]).all(0)&(r[nz]>1000);F=E&(ss[k,p]>ss[k,m])
  h=row(i).astype(float);d=row(j)-h;M=d@one
  x=(M[:,c,None]-d[:,p])/(tot[c]-1);z=(M[:,b]-d[:,m])/(tot[b]-1)
  mu=M/tot;t=(mu.sum(1)[:,None]-mu[:,c,None]-mu[:,b])/23
  A=x-t;B=t-z;C=d[:,p]-x;D=z-d[:,m]
  start=h[:,p]-h[:,m];end=start+d[:,p]-d[:,m];gain=end-start
  assert (np.abs(A+B+C+D-gain)<1e-10).all()
  need=(end>0)&(end-A<=0);suff=start+A>0
  data=np.stack([np.ones_like(A),start,end,gain,A,B,C,D,need,suff,need&suff,start+B>0,start+A+B>0,A>B,end>0],axis=1)
  for l,mask in enumerate((E,F)):Z[c,a,l]+=data@(w*mask)
 if i%1500==0:print(i,mae,flush=True)
assert mae<2e-6
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=Z,n=cnt,ap=ap.mean(0),max_error=mae)
print('complete',mae,flush=True)
