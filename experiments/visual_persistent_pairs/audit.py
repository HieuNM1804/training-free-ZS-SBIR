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
group_file=Path(__file__).with_name('group.npy');assert sha(group_file.read_bytes())=="91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0"
group=np.load(group_file);assert group.shape==(N,) and group.sum()==2291
source={};cnt=np.bincount(classes)
def row(i):return files[i%2][i//2]
for i,s in enumerate(src):source.setdefault(s,[]).append(i)
assert len(source)==2500
classrows=[np.flatnonzero(classes==j) for j in range(25)]
result=np.zeros((25,2,2,2,13));mae=0
for i in range(N):
 c=classes[i];ids=source[src[i]];assert i in ids
 siblings=[j for j in ids if j!=i];others=classrows[c][src[classrows[c]]!=src[i]]
 def score(ix):return ((torch.from_numpy(row(ix).copy())+1)*.5).clamp(torch.finfo(torch.float32).eps,1.).numpy()
 kd=score(i);k=3;o=torch.from_numpy(kd[k]).topk(G,sorted=True).indices.numpy();rel=gallery==c
 r=np.where(rel[o])[0]+1;R=len(r);n=r-np.arange(1,R+1);mae=max(mae,abs((1.-n/r).mean()-ap[i,k]));nz=n>0;w=n[nz]/(R*r[nz]);p=o[r[nz]-1];y=o[~rel[o]]
 for a in (0,1):
  m=y[np.random.default_rng([42+a,i,k]).integers(n[nz])];assert (gallery[m]!=c).all()
  rng=np.random.default_rng([42+a,i,k,167]);lt=kd[:,p]<kd[:,m];tied=kd[:,p]==kd[:,m];both=lt.all(0);eligible=both&bool(siblings)
  ss=score(int(rng.choice(siblings)))[k] if siblings else kd[k];od=score(int(rng.choice(others)))[k]
  good=ss[p]>ss[m];alt=od[p]>od[m]
  X=np.stack([np.ones_like(w),both,eligible,eligible&good,eligible&alt,lt[0],lt[1],lt[2],lt[3],tied.any(0),lt[1:].all(0),lt[3]&good,lt[3]&alt])
  result[c,a,int(group[i])]+=np.stack([X@w,X@(w*(r[nz]>1000))])
 if i%1000==0:print(i,mae,flush=True)
assert mae<2e-6
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=result,n=cnt,ap=ap.mean(0),max_error=mae)
print('complete',mae,flush=True)
