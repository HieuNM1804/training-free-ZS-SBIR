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

ids=ids[:,:,np.r_[0:256,1024:1280]];K=512
print('verified',time.monotonic()-start,flush=True)
# Rows are already scored. No inference.
def gather(rows,src):return np.concatenate([src[i][rows[(rows>=7090)==i]-7090*i] for i in range(2)])
allrows=[(gather(Q,key),gather(Q,rank)) for Q in pools]
def masses(c,p,n):
 x,r=allrows[c];lo=x[:,:,p].transpose(1,2,0).copy();hi=x[:,:,n].transpose(1,2,0).copy()
 ok=lo<hi;w=ok/(float(len(ph[c]))*r[:,:,p].transpose(1,2,0))
 u=1./(len(ph[c])*(17100-len(ph[c])))
 return lo,hi,w,ok,u
from numba import njit
@njit
def best(A,B,X,Y,S,T,closed):
 I=B.argsort();J=Y.argsort();w=S.copy();v=T.copy();i=j=0;ans=0.
 while i<len(I) and j<len(J):
  a=I[i];b=J[j]
  if B[a]<=Y[b]:
   k=j
   while k<len(J) and (v[J[k]]<=0 or X[J[k]]>B[a] or (not closed and X[J[k]]==B[a])):k+=1
   if k==len(J):i+=1;continue
   b=J[k]
  else:
   k=i
   while k<len(I) and (w[I[k]]<=0 or A[I[k]]>Y[b] or (not closed and A[I[k]]==Y[b])):k+=1
   if k==len(I):j+=1;continue
   a=I[k]
  z=min(w[a],v[b]);w[a]-=z;v[b]-=z;ans+=z
  while i<len(I) and w[I[i]]<=0:i+=1
  while j<len(J) and v[J[j]]<=0:j+=1
 return ans
rng=np.random.default_rng(42)
for _ in range(1200):
 A,X=rng.integers(0,6,(2,6));B=A+rng.integers(1,6,6);Y=X+rng.integers(1,6,6);S,T=rng.random((2,6))
 mask=np.arange(64)[:,None]>>np.arange(6)&1
 for closed in (False,True):
  C=((A[:,None]<=Y)&(B[:,None]>=X)) if closed else ((A[:,None]<Y)&(B[:,None]>X))
  opt=(mask@S+(((1-mask)@C)>0)@T).min();assert abs(best(A,B,X,Y,S,T,closed)-opt)<1.e-10
print('2400 exact checks',flush=True)
out=np.zeros((300,5,2,3,2))
for e,(c,d) in enumerate(ix):
 p,n=ids[e];a,b,s,ok,u=masses(c,p,n);x,y,t,yes,v=masses(d,n,p)
 for j in range(5):
  F=np.stack([s[j].sum(1),ok[j].sum(1)*u]);G=np.stack([t[j].sum(1),yes[j].sum(1)*v]);L=np.zeros_like(F);R0=L.copy()
  for k in np.flatnonzero((F[0]>0)&(G[0]>0)):
   z=ok[j,k];r=yes[j,k];A=a[j,k,z];B=b[j,k,z];X=x[j,k,r];Y=y[j,k,r];S=s[j,k,z];T=t[j,k,r]
   for z0,(P,Q) in enumerate(((S,T),(S*0+u,T*0+v))):
    L[z0,k]=best(A,B,X,Y,P,Q,False);R0[z0,k]=best(A,B,X,Y,P,Q,True)
  assert (L>=-1e-12).all() and (L<=np.minimum(F,G)+1e-10).all()
  out[e,j]=np.stack((np.minimum(F,G),L,R0),1).reshape(2,3,2,K//2).mean(-1)*len(ph[c])*len(ph[d])
 if e%20==0:print(e,round(time.monotonic()-start,1),flush=True)
np.savez_compressed('agg.npz',e=ix,z=out,n=np.bincount(h[:,0].astype(int)))
rec=dict(sec=time.monotonic()-start,sha=digest(Path('agg.npz')),N=len(h),K=K)
Path('result.json').write_text(json.dumps(rec));print(rec)
