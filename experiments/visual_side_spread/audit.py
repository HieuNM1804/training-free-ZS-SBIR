"""Kaggle only. Analyze scores already committed by the evaluator. No score changes."""
from pathlib import Path
import json,numpy as np,hashlib,torch
from experiments.one_sketch.evaluate import ext1_paths,data
from experiments.one_sketch.path_pairs import links
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path('/kaggle/working/visual175');N=14179;G=17100
names=sorted(data.UNSEEN_CLASSES['sketchy_1']);photos,paths=ext1_paths(names,True)
classes=np.array([names.index(p.parent.name)for p in paths]);src=np.array(links(photos,paths));gallery=np.array([names.index(p.parent.name)for p in photos]);assert (classes==gallery[src]).all()
files=[];ap=np.empty((N,5));hashes=[]
for gpu in (0,1):
 d=root/str(gpu)/'image';p=d/'scored175.f32';m=len(paths[gpu::2]);assert p.stat().st_size==4*5*m*G
 M=np.memmap(p,dtype=np.float32,mode='r',shape=(m,5,G));files.append(M)
 with np.load(d/'full/paired.npz')as z:
  v=z['path_data'];assert v.shape==(m,5,32);np.testing.assert_array_equal(classes[gpu::2],z['class_ids']);assert z['modes'][[0,2,6,5,1]].tolist()==['CLIP','NP','Qfix','Pfix','FP'];ap[gpu::2]=z['ap_all'][:,[0,2,6,5,1]]
  for i in range(m):
   for k in range(5):assert sha(M[i,k].tobytes())==v[i,k].tobytes().hex()
  hashes.append(sha(v.tobytes()))
print('verified',N,hashes,flush=True)
def row(i):return files[i%2][i//2]
rng=np.random.default_rng(42);side=np.zeros(G,bool)
for c in range(25):side[rng.permutation(np.where(gallery==c)[0])[::2]]=True
parts=[np.ones(G,bool),side,~side];maps=[]
for mask in parts:
 one=np.eye(25)[gallery[mask]];maps.append(one/one.sum(0))
count=np.bincount(classes);out=np.zeros((25,3,2,4));effect=np.zeros((25,3,6));torch.set_num_threads(1)
for st in range(0,N,50):
 ids=np.arange(st,min(st+50,N));c=classes[ids];i=np.arange(len(ids));
 z=np.stack([row(idx) for idx in ids]);mar=[];acc=[ap[ids]]
 for k,mask in enumerate(parts):
  y=z[:,:,mask];v=y@maps[k];neg=(v.sum(-1)-v[i,:,c])/24
  m=v[i,:,c]-neg
  sq=(y.astype(float)**2)@maps[k];second=(sq.sum(-1)-sq[i,:,c])/24
  std=np.sqrt(second-neg**2);assert std.min()>0
  between=((v*v).sum(-1)-v[i,:,c]**2)/24-neg**2
  within=std**2-between;assert min(between.min(),within.min())>0
  mar.append(np.stack([m,std,m/std,between,within],2))
  if k:
   order=torch.from_numpy(y).argsort(dim=-1,descending=True,stable=True).numpy();pos=(gallery[mask][order]==c[:,None,None])
   acc.append(((pos.cumsum(-1)/np.arange(1,pos.shape[-1]+1))*pos).sum(-1)/pos.sum(-1))
 for l,new in enumerate((2,3,4)):
  s0,s1=mar[0][:,1].T,mar[0][:,new].T
  m,t,d,g,w=s1-s0
  fac=-(s0[0]+s1[0])/(2*(s0[1]+s1[1])*s0[1]*s1[1]);direct=.5*m*(1/s0[1]+1/s1[1]);vb=fac*g;vw=fac*w
  np.testing.assert_allclose(d,direct+vb+vw,atol=1e-10)
  np.add.at(effect[:,l],c,np.stack((direct,vb,vw,d,m,t),axis=1))
  for k,h in ((1,2),(2,1)):
   da=acc[h][:,new]-acc[h][:,1];dm=mar[k][:,new]-mar[k][:,1]
   for j,sign in enumerate((1,-1)):
    valid=da*sign>0;matches=(np.sign(dm[:,[0,2]])*sign+1)*.5
    np.add.at(out[:,l,j],c,np.column_stack([valid,matches*valid[:,None],np.abs(da)*valid]))
 if st%3000==0:print('rows',st,flush=True)
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=out,n=count,ap=ap.mean(0),e=effect);print('complete',flush=True)
