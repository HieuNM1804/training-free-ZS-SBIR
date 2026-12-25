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
rng=np.random.default_rng(42);anchors=np.stack([rng.choice(u,len(y)) for u in pools],1)
neg=rng.integers(0,23,size=(len(y),25));classes=np.arange(25)
for c in classes:
 lo=np.minimum(y,c);hi=np.maximum(y,c);v=neg[:,c];v+=(v>=lo);v+=(v>=hi)
 assert ((v!=c)&(v!=y)).all()
place=anchors[np.arange(len(y))[:,None],neg]
def read(z,j,p):
 v=np.empty((len(p),5),dtype=z[0].dtype)
 for i in (0,1):
  mask=(j>=7090)==i;v[mask]=z[i][j[mask]-7090*i,:,p[mask]]
 return v
out=[];err=0.;mass=0.;count=0
print('verified',time.monotonic()-start,flush=True)
for i,c in enumerate(y):
 a=int(i>=7090);r=rank[a][i-a*7090];k=key[a][i-a*7090];pos=np.flatnonzero(g==c);other=np.flatnonzero(g!=c)
 assert r.min()==1 and r.max()==17100
 n=other[np.argsort(r[0,other])];m=np.searchsorted(r[0,n],r[0,pos]);ok=m>0
 p=pos[ok];w=1./(len(pos)*r[0,p].astype(float));m=m[ok];err=max(err,abs(w@m-1+h[i,2]));assert err<1e-6
 rows=[]
 for v,weight in [(m-1,w),(rng.integers(m),m*w)]:
  d=n[v];b=g[d];assert (b!=c).all() and (r[0,d]<r[0,p]).all()
  x=k[:,p].T.astype(float)-k[:,d].T;ok1=r[:,p].T<r[:,d].T;assert not ok1[:,0].any()
  tt=[]
  for indices in [anchors[i,b],place[i,b]]:
   z=read(key,indices,d).astype(float)-read(key,indices,p);ok2=read(rank,indices,d)<read(rank,indices,p)
   u=x+z;assert np.all((u>0)==((x+1)+(z-1)>0))
   ff=[]
   for a1 in [3,4,1]:
    f=ok1[:,a1]&~ok1[:,2];l=~ok1[:,a1]&ok1[:,2];old=ok2[:,2];new=ok2[:,a1]
    def diff(A):return A[:,a1]*1.-A[:,2]
    tie=((x==0)|(z==0)|(u==0))[:,[a1,2]].any(1)
    # Sign of U+V equals the forward decision. Half-credit for exact ties.
    V=x-z;u0,u1=u[:,2],u[:,a1];v0,v1=V[:,2],V[:,a1]
    H=lambda z:0.5+0.5*np.sign(z)
    cu=.5*(H(u1+v0)-H(u0+v0)+H(u1+v1)-H(u0+v1));cv=H(u1+v1)-H(u0+v0)-cu
    np.testing.assert_array_equal(cu+cv,H(x[:,a1])-H(x[:,2])) if i<2 else None
    arr=np.stack([np.ones(len(p)),f,l,u0>0,(u0>0)&f,old&f,diff(u),diff(x),diff(z),cu,cv,cu*f,cv*f,cu*l,cv*l,tie,cu*(~tie),cv*(~tie),((u0<=0)&(u1>0)),((u0>0)&(u1<=0)),old,diff(u>0),cu*(u0>0),cu*(u0<=0),f&old&~new,f&~old&new],1)
    ff.append(weight@arr)
   tt.append(ff)
  rows.append(tt)
 out.append(rows);mass+=w@m;count+=len(p)
 if i%1000==0:print(i,round(time.monotonic()-start,1),flush=True)
x=np.asarray(out);assert x.shape==(len(y),2,2,3,26) and np.isfinite(x).all()
t=np.zeros((25,2,2,3,26));np.add.at(t,y,x)
np.savez('agg.npz',s=t,n=np.bincount(y),ap=h[:,2:7].mean(0),cls=np.arange(25))
rec=dict(err=err,count=count,mass=float(mass/len(y)),sec=time.monotonic()-start,sha=digest(Path('agg.npz')))
Path('result.json').write_text(json.dumps(rec));print(rec)
