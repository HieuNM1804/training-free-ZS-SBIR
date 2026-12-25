"""Post-score only. No encoder, retrieval interface or GPU."""
from pathlib import Path
import os,sys,hashlib,json,time
import numpy as np
os.nice(10)
start=time.monotonic()
R=Path('/kaggle/working/visual128')
lock=json.loads(Path('lock.json').read_bytes())
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for part in iter(lambda:f.read(1<<22),b''):h.update(part)
 return h.hexdigest()
assert digest(Path(__file__))==lock['script']
obs=[];rank=[];key=[]
for i in range(2):
 d=R/str(i);t=lock['input'][i]
 for k,f in [('sha','obs.npz'),('rank','rank.npy'),('score','sort_key.bin')]:assert digest(d/f)==t[k]
 obs.append(dict(np.load(d/'obs.npz',allow_pickle=False)))
 a=np.load(d/'rank.npy',mmap_mode='r');assert a.shape==(7090-i,5,17100)
 rank.append(a);key.append(np.memmap(d/'sort_key.bin',dtype='float32',mode='r',shape=a.shape))
h=np.concatenate([o['hist'] for o in obs]);g=obs[0]['g'].astype(int);assert np.array_equal(g,obs[1]['g'])
y=h[:,0].astype(int);assert len(y)==14179 and (g[h[:,1].astype(int)]==y).all()
pools=[np.flatnonzero(y==j) for j in range(25)]

rng=np.random.default_rng(42)
ix=np.array([(c,j) for c in range(25) for j in range(c+1,25)])
ph=[np.flatnonzero(g==c) for c in range(25)];K=2048
ids=np.array([np.stack([rng.choice(ph[c],K),rng.choice(ph[j],K)]) for c,j in ix]);assert ids.shape==(300,2,K)
# Original and crossed images, indexed by the first endpoint.
swap=np.arange(K)^1
T=np.zeros((300,2,2,4,2,K));print('verified',time.monotonic()-start,flush=True)
for c,Q in enumerate(pools):
 def group(src):return np.concatenate([src[j][Q[(Q>=7090)==j]-7090*j] for j in range(2)],0)
 keys=group(key);rk=group(rank)
 for e in np.flatnonzero((ix==c).any(1)):
  side=int(ix[e,1]==c);a,b=ids[e];p=np.concatenate([a,a]);n=np.concatenate([b,b[swap]])
  if side:p,n=n,p
  for i in range(0,len(Q),128):
   sl=slice(i,i+128);s=keys[sl];r=rk[sl];old=s[:,0,p]<s[:,0,n]
   for j,v in enumerate((1,2,3,4)):
    wrong=s[:,v,p]<s[:,v,n];w=wrong/(len(ph[c])*r[:,v,p].astype(float))
    T[e,side,:,j,0]+=np.sum(w*old,0).reshape(2,K)
    T[e,side,:,j,1]+=np.sum(w*~old,0).reshape(2,K)
 del keys,rk
 print(c,round(time.monotonic()-start,1),flush=True)
scale=np.array([len(ph[c])*len(ph[j]) for c,j in ix])[:,None,None,None]
A,B=T[:,0,0],T[:,1];out=[]
for partner in (B[:,0],B[:,1],B[:,1].take(swap,axis=-1),B[:,0].take(swap,axis=-1)):
 tab=np.concatenate((np.minimum(A,partner),np.minimum(A.sum(2),partner.sum(2))[:,:,None]),2)
 out.append(tab.reshape(300,4,3,2,K//2).mean(-1)*scale)
out=np.stack(out,axis=1)
np.savez_compressed('agg.npz',e=ix,z=out,n=np.bincount(y),ap=h[:,2:7].mean(0))
rec=dict(sec=time.monotonic()-start,sha=digest(Path('agg.npz')),N=len(y),K=K)
Path('result.json').write_text(json.dumps(rec));print(rec)
