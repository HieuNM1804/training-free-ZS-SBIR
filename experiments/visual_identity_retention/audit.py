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
def win(x):return (x>0)+.5*(x==0)
# Four strata: all low sources, low restricted, other restricted and one-way low.
A=np.zeros((25,4,4,4));ns=np.zeros((25,4),int)
for c,ix in enumerate(classrows):
 p,idx=np.unique(src[ix],return_inverse=True);assert len(p)==100
 sim=np.stack([row(i)[:,p] for i in ix]).astype(float)
 g=group[ix];d=sim[np.arange(len(ix)),:,idx][:,:,None]-sim
 assert d.shape==(len(ix),4,100)
 ns[c,3]=g.sum()*99
 A[c,3,:,0]=win(d[g]).sum((0,2))-.5*g.sum()
 A[c,3,:,1]=d[g].sum((0,2))
 masks=[[(idx==i)&q for i in range(100)]for q in (g,~g)]
 both=np.array([[a.any() for a in qs]for qs in masks]).all(0)
 for i,j in zip(*np.triu_indices(100,1)):
  if not masks[0][i].any() or not masks[0][j].any():continue
  for band in ([0,1,2] if both[i] and both[j] else [0]):
   mi=masks[int(band==2)]
   l=d[mi[i],:,j][:,None,:];r=d[mi[j],:,i][None,:,:];u=(l+r)/2
   A[c,band]+=np.stack([win(u).mean((0,1)),u.mean((0,1)),((l>0)&(r>0)).mean((0,1)),(u==0).mean((0,1))],-1)
   ns[c,band]+=1
 if c%5==0:print(c,ns[c],flush=True)
assert ns[:,3].sum()==2291*99 and (ns[:,1]==ns[:,2]).all()
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=A,n=ns,ap=ap.mean(0));print('complete',ns.sum(0),flush=True)
