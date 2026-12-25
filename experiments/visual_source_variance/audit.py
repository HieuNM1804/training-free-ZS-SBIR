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
# Exact photo expectations, conditional on the two classes.
Gmap=np.eye(25)[gallery];Gmap/=Gmap.sum(0)
count=np.zeros(25,int);data=np.zeros((25,4,25,4))
for g,ids in source.items():
 if len(ids)<2:continue
 c=gallery[g];count[c]+=1
 z=np.stack([row(i)for i in ids]).astype(float);means=z@Gmap
 delta=means[:,:,c,None]-means
 q=delta.var(0,ddof=1);v=z.var(0,ddof=1)@Gmap-means.var(0,ddof=1)
 assert v.min()>-1e-10
 interaction=v[:,c,None]+v
 if count[c]==1:
  for b in [(c+1)%25,(c+2)%25]:
   sub=z[:,:,gallery==b];ref=z[:,:,gallery==c];w=0
   for i in range(len(z)):
    for j in range(i):
     u=ref[i]-ref[j];y=sub[i]-sub[j];w+=np.mean(u*u,1)+np.mean(y*y,1)-2*u.mean(1)*y.mean(1)
   np.testing.assert_allclose(w/(len(z)*(len(z)-1)),(q+interaction)[:,b],atol=1e-10)
 data[c]+=np.stack([q,interaction,delta.mean(0),delta.mean(0)**2],axis=-1)
assert min(count)>0;data/=count[:,None,None,None]
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=data,n=count,ap=ap.mean(0))
print('complete',count.sum(),flush=True)
