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
par=np.zeros(G,int)
for c in range(25):
 ix=np.flatnonzero(gallery==c);par[ix]=np.arange(len(ix))%2
basis=np.eye(50)[gallery*2+par];counts=basis.sum(0).reshape(25,2)
assert counts.min()>1
classrows=[np.flatnonzero(classes==j)for j in range(25)]
one=np.eye(25)[gallery];tot=one.sum(0);assert min(tot)>1
result=np.zeros((25,2,4,2,3,12));mae=0
for i in range(N):
 c=classes[i];ids=source[src[i]];assert i in ids
 siblings=[j for j in ids if j!=i];others=classrows[c][src[classrows[c]]!=src[i]]
 v=row(i);u=torch.from_numpy(v.copy());kd=((u+1)*.5).clamp(torch.finfo(u.dtype).eps,1.)
 order=kd.topk(G,dim=1,sorted=True).indices.numpy();kd=kd.numpy();rel=gallery==c
 mu=(means[c]*cnt[c]-sum(row(j).astype(float)for j in ids))/(cnt[c]-len(ids))
 mp=mu@one;vp=v@one
 for k,o in enumerate(order):
  r=np.where(rel[o])[0]+1;R=len(r);n=r-np.arange(1,R+1);mae=max(mae,abs((1.-n/r).mean()-ap[i,k]));nz=n>0;w=n[nz]/(R*r[nz]);p=o[r[nz]-1];y=o[~rel[o]]
  for a in (0,1):
   m=y[np.random.default_rng([42+a,i,k]).integers(n[nz])];b=gallery[m];assert (b!=c).all()
   rng=np.random.default_rng([42+a,i,k,167]);same=np.zeros(len(p),bool)
   if siblings:
    j=int(rng.choice(siblings));other=row(j)[k];same=(other[p]>other[m])&(kd[k,p]<kd[k,m])
    delta=other.astype(float)-v[k];sums=(delta@basis).reshape(25,2)
    def terms(side):
     if side is None:
      d=sums.sum(1);count=tot;ip=im=1
     else:
      d=sums[:,side];count=counts[:,side];ip=(par[p]==side).astype(int);im=(par[m]==side).astype(int)
     base=d/count;C=(base.sum()-base[c]-base[b])/23
     U=(d[c]-ip*delta[p])/(count[c]-ip)-C
     V=C-(d[b]-im*delta[m])/(count[b]-im)
     return U,V
    U,V=terms(None);U0,V0=terms(0);U1,V1=terms(1);M=delta[p]-delta[m];L=M-U-V
    assert (M[same]>0).all()
    valid=kd[k,p]<kd[k,m]
    def terms_for(same):return np.stack([np.ones_like(w),same,same*M,same*U,same*V,same*L,same&(U0>0)&(U1>0),same&(V0>0)&(V1>0),same&(U>V),same&(U>0),same&(V>0),same&(L>0)])
    X=np.stack([terms_for(q)for q in (same,valid,valid&~same)])
   else:X=np.zeros((3,12,len(p)));X[:,0]=1
   result[c,a,k]+=np.stack([X@w,X@(w*(r[nz]>1000))])
 if i%1000==0:print(i,mae,flush=True)
assert mae<2e-6
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=result,n=cnt,ap=ap.mean(0),max_error=mae)
print('complete',mae,flush=True)
