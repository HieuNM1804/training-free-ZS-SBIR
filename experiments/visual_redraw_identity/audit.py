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
A=np.zeros((25,2,2,4,8));ns=np.zeros((25,2,2),int);err=0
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
 for k,sel in enumerate(ids):
  for l,opp in enumerate(ids):
   if k!=l:idwin[sel]+=win(d[sel,:,l][:,None,:]+d[opp,:,k][None,:,:]).mean(1)/99
 for k,sel in enumerate(ids):
  diff=d[sel][:,:,np.arange(100)!=k];X=np.stack([win(diff).mean(2),idwin[sel],diff.mean(2),diff.std(2),mb[sel],ap[ix[sel]],np.broadcast_to(alt[sel,:1],(len(sel),4)),np.broadcast_to(alt[sel,1:],(len(sel),4))],2)
  for b in (0,1):
   m=alt[sel,b];lo,hi=np.where(m[None,:]-m[:,None]>=.30)
   if len(lo):
    A[c,b]+=np.stack([X[lo].mean(0),X[hi].mean(0)]);ns[c,b]+=[1,len(lo)]
 if c%5==0:print(c,ns[c],err,flush=True)
assert err<2e-6
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=A,n=ns,ap=ap.mean(0),max_error=err);print('complete',ns.sum(0),flush=True)
