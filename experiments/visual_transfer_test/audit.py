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
rng=np.random.default_rng(42);side=np.zeros(G,bool)
for c in range(25):side[rng.permutation(np.where(gallery==c)[0])[::2]]=True
parts=[np.ones(G,bool),side,~side];maps=[]
for mask in parts:
 one=np.eye(25)[gallery[mask]];maps.append(one/one.sum(0))
count=np.bincount(classes);data=np.zeros((25,2,2,4));torch.set_num_threads(1)
for st in range(0,N,50):
 ids=np.arange(st,min(st+50,N));c=classes[ids];i=np.arange(len(ids));
 z=np.stack([row(idx) for idx in ids]);mar=[];acc=[ap[ids]]
 for k,mask in enumerate(parts):
  y=z[:,:,mask];v=y@maps[k];neg=(v.sum(-1)-v[i,:,c])/24
  m=v[i,:,c]-neg
  sq=(y.astype(float)**2)@maps[k];second=(sq.sum(-1)-sq[i,:,c])/24
  std=np.sqrt(second-neg**2);assert std.min()>0
  mar.append(np.stack([m,std,m/std],2))
  if k:
   order=torch.from_numpy(y).argsort(dim=-1,descending=True,stable=True).numpy();pos=(gallery[mask][order]==c[:,None,None])
   acc.append(((pos.cumsum(-1)/np.arange(1,pos.shape[-1]+1))*pos).sum(-1)/pos.sum(-1))
 for k,h in ((1,2),(2,1)):
  for l,(old,new) in enumerate(((1,2),(2,3))):
   da=acc[h][:,new]-acc[h][:,old]
   dm=mar[k][:,new]-mar[k][:,old]
   for j,sign in enumerate((1,-1)):
    valid=(da*sign>0)
    matches=(np.sign(dm[:,[0,2]])*sign+1)*.5
    np.add.at(data[:,l,j],c,np.column_stack([valid,matches*valid[:,None],np.abs(da)*valid]))
 if st%3000==0:print('rows',st,flush=True)
assert (data[:,:,:,0].sum(-1)<=count[:,None]*2).all()
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=data,n=count,ap=ap.mean(0));print('complete',flush=True)
