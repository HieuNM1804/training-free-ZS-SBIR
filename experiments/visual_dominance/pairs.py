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

from numba import njit
@njit
def cost(P,N,X,Y,S,T):
 # P,N are scores on i, X,Y on j. Admit i when P<=X. Use smallest eligible N>=Y.
 I=P.argsort();J=X.argsort();idx=N.argsort().argsort();rev=N.argsort();q=1
 while q<len(P):q*=2
 tree=np.full(2*q,-np.inf);w=S.copy();ans=0.;cursor=0
 for j in J:
  while cursor<len(I) and P[I[cursor]]<=X[j]:
   i=I[cursor];cursor+=1;a=q+idx[i];tree[a]=N[i]
   while a>1:
    a//=2;tree[a]=max(tree[2*a],tree[2*a+1])
  cap=T[j]
  while cap>0 and tree[1]>=Y[j]:
   a=1
   while a<q:
    a*=2
    if tree[a]<Y[j]:a+=1
   i=rev[a-q];u=min(cap,w[i]);ans+=u;cap-=u;w[i]-=u
   if w[i]<=0:
    tree[a]=-np.inf
    while a>1:
     a//=2;tree[a]=max(tree[2*a],tree[2*a+1])
 return ans
mask=np.arange(64)[:,None]>>np.arange(6)&1
for _ in range(1600):
 P,N,X,Y=rng.integers(0,6,(4,6)).astype('float32');S,T=rng.random((2,6))
 C=(P[:,None]<=X)&(N[:,None]>=Y)
 opt=(mask@S+(((1-mask)@C)>0)@T).min();assert abs(cost(P,N,X,Y,S,T)-opt)<1.e-10
print('1600 checks passed',flush=True)
def vals(c,p,n):
 x,r=allrows[c];P=x[:,:,p].transpose(1,2,0).copy();N=x[:,:,n].transpose(1,2,0).copy()
 w=1./(float(len(ph[c]))*r[:,:,p].transpose(1,2,0).astype(float))
 return P,N,np.stack([w,np.full_like(w,1./(len(ph[c])*(17100-len(ph[c]))))])
out=np.zeros((300,5,2,3,2))
for e,(c,d) in enumerate(ix):
 p,n=ids[e];a,b,s=vals(c,p,n);y,x,t=vals(d,n,p)
 for j in range(5):
  lo=(s[:,j]*(a[j]<=b[j])).sum(-1);hi=(t[:,j]*(y[j]<=x[j])).sum(-1);L=np.zeros_like(lo)
  for k in np.flatnonzero(lo[0]+hi[0]>0):
   for u in range(2):
    L[u,k]=cost(a[j,k],b[j,k],x[j,k],y[j,k],s[u,j,k],t[u,j,k])
  assert (L>=0).all() and (L<=lo+hi+1.e-10).all()
  out[e,j]=np.stack([lo+hi,np.minimum(lo,hi),L],1).reshape(2,3,2,K//2).mean(-1)*len(ph[c])*len(ph[d])
 if e%20==0:print(e,round(time.monotonic()-start,1),flush=True)
np.savez_compressed('agg.npz',e=ix,z=out,n=np.bincount(h[:,0].astype(int)))
rec=dict(sec=time.monotonic()-start,sha=digest(Path('agg.npz')),N=len(h),K=K)
Path('result.json').write_text(json.dumps(rec));print(rec)
