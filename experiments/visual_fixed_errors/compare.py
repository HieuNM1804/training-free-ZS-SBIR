import numpy as np, torch as t,os,json,hashlib,time
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
R=Path('/kaggle/working/visual128');i=int(os.environ['CUDA_VISIBLE_DEVICES']);start=time.monotonic();paths=[R/str(a) for a in [0,1]]
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
for p in paths:
 m=json.loads((p/'done.json').read_text());assert all(m[k]==digest(p/f) for k,f in [('sha','obs.npz'),('rank','rank.npy'),('score','sort_key.bin')])
H=[np.load(d/'obs.npz') for d in paths];g=H[0]['g'];assert np.array_equal(g,H[1]['g']);h=np.concatenate([z['hist'] for z in H]);n=len(h);assert n==14179 and len(g)==17100
rank=[np.load(p/'rank.npy',mmap_mode='r') for p in paths];key=[np.memmap(p/'sort_key.bin',dtype=np.float32,shape=rank[j].shape,mode='r') for j,p in enumerate(paths)]
# Query-level post-score arrays stay on Kaggle. Ordered index 0..7089 then 7090..14178.
y=h[:,0].astype(int);src=h[:,1].astype(int);assert (g[src]==y).all()
rng=np.random.default_rng(42);pool={s:np.where(src==s)[0] for s in np.unique(src)};byclass=[np.where(y==c)[0] for c in range(25)];links=[]
for j,s in enumerate(src):
 u=pool[s];u=u[u!=j];v=byclass[y[j]];v=v[src[v]!=s];links.append([j,rng.choice(u) if len(u) else j,rng.choice(v)])
links=np.array(links);assert (links[:,1]==links[:,0]).sum()==1
print('index ok',time.monotonic()-start,flush=True)
ix=[(t.tensor(np.flatnonzero(g==c),device='cuda'),t.tensor(np.flatnonzero(g!=c),device='cuda')) for c in range(25)]
# True means negative precedes positive. Compute intersections using boolean arrays.
def split(r,m):return r.index_select(-1,m[0]).unsqueeze(-1),r.index_select(-1,m[1]).unsqueeze(-2)
def read(a,j):return a[int(j>=7090)][j if j<7090 else j-7090]
def arr(a,j):return t.tensor(np.array(read(a,j),dtype=np.float32),device='cuda')
allrows=[];counts=[];err=0.
for q in range(*((0,7090) if i==0 else (7090,n))):
 m=ix[y[q]];r=arr(rank,q);p,d=split(r[0],m);w=p[:,0].double().reciprocal()/len(p);bad=d<p
 u,v=split(arr(key,q)[0],m);tie=(v==u);base=bad.sum(1,dtype=t.int32);L=w@base.double();rows=[];cnt=[]
 for pos,j in enumerate(links[q]):
  a,b=split(r if pos==0 else arr(rank,j),m);c,e=split(arr(key,j),m);orig=b[2]<a[2];tied=tie|(c[2]==e[2]);xs=[]
  for k in [3,4,1]:
   new=b[k]<a[k];f=orig&~new;z=new&~orig
   if pos==0:cnt.append(t.stack([x.sum(dtype=t.int32) for x in (f,z)]))
   strict=tied|(c[k]==e[k]);f=f&bad;z=z&bad;both=bad&orig&new
   xs.extend([x.sum(1,dtype=t.int32) for x in [f,z,both,f&strict,z&strict]])
  rows.append(t.stack(xs).reshape(3,5,-1).double()@w)
 row=t.stack(rows).cpu().numpy();err=max(err,float(abs(L.item()+h[q,2]-1)));assert err<1e-9 and row[:,:,:3].sum(2).max()<=1-h[q,2]+1e-9
 allrows.append(row);counts.append(t.stack(cnt).cpu().numpy())
 if q%1000==0:print(q,err,round(time.monotonic()-start,1),flush=True)
local=slice(0,7090) if i==0 else slice(7090,None)
np.savez_compressed('pair.npz',rows=allrows,counts=counts,links=links[local]);Path('pair.json').write_text(json.dumps(dict(sha=digest('pair.npz'),elapsed=time.monotonic()-start,err=err)))
