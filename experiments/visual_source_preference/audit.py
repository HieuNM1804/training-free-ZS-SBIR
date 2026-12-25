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
def win(x):return (x>0)+.5*(x==0)
A=np.zeros((25,2,2,4,4,3));ns=np.zeros((25,2,2),int);err=0
for c,ix in enumerate(classrows):
 p,idx=np.unique(src[ix],return_inverse=True);assert len(p)==100
 sim=np.stack([row(i)[:,p] for i in ix]).astype(float)
 d=sim[np.arange(len(ix)),:,idx][:,:,None]-sim
 missing=np.ones(G,bool);missing[src]=False;non=(gallery==c)&missing;neg=(gallery!=c)&missing
 alt=np.zeros((len(ix),2));mb=np.zeros((len(ix),4));idwin=np.zeros_like(mb)
 for j,i in enumerate(ix):
  kd=((torch.from_numpy(row(i)[3].copy())+1)*.5).clamp(torch.finfo(torch.float32).eps,1.)
  o=kd.topk(G,sorted=True).indices.numpy();r=np.where(gallery[o]==c)[0]+1;pr=np.arange(1,len(r)+1)/r
  err=max(err,abs(pr.mean()-ap[i,3]));t=o[r-1];alt[j]=[pr[t!=src[i]].mean(),pr[missing[t]].mean()]
  mb[j]=row(i)[:,non].mean(1,dtype=float)-row(i)[:,neg].mean(1,dtype=float)
 ids=[np.where(idx==k)[0]for k in range(100)]
 mu=np.stack([sim[sel].mean(0)for sel in ids])
 for k,sel in enumerate(ids):
  oth=np.flatnonzero(np.arange(100)!=k)
  ref=np.stack([np.flatnonzero((np.arange(100)!=k)&(np.arange(100)!=l))for l in oth]);assert ref.shape==(99,98)
  base=mu[:,:,k,None]-mu[:,:,oth]
  i=np.arange(99)[:,None];delta=base[ref,:,i]
  null=delta.mean(1).T
  assert np.max(np.abs(null-(base.sum(0)-base[k]-base[oth,:,np.arange(99)].T)/98))<1e-10
  vec=d[sel][:,:,oth]
  val=vec[:,:,None,:]-np.stack([np.zeros_like(null),null,delta[:,::2].mean(1).T,delta[:,1::2].mean(1).T])[None].transpose(0,2,1,3)
  X=np.stack([win(val).mean(-1),val.mean(-1),val.var(-1)],-1)
  for b in (0,1):
   m=alt[sel,b];lo,hi=np.where(m[None,:]-m[:,None]>=.30)
   if len(lo):
    A[c,b]+=np.stack([X[lo].mean(0),X[hi].mean(0)]);ns[c,b]+=[1,len(lo)]
 if c%5==0:print(c,ns[c],err,flush=True)
assert err<2e-6
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=A,n=ns,ap=ap.mean(0),max_error=err);print('complete',ns.sum(0),flush=True)
