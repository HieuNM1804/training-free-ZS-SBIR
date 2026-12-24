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
rows=[];ref=np.concatenate([np.load(p/'pair.npz')['links'] for p in paths]);assert np.array_equal(links,ref)
def num(x):return x.sum(1,dtype=t.int32).double()
def adjacent(order):
 x=order[2,0].argsort();return x[:len(x)//2*2].reshape(-1,2)
def block(common,fx,fy,edges):
 a,b=edges.T;match=common[:,a]&common[:,b];x=fx[:,a]&match;z=fx[:,b]&match;u=fy[:,a];v=fy[:,b]
 bm=num(x)+num(z);cm=num(x&u)+num(z&v);swapped=num(x&v)+num(z&u)
 return [bm,cm,(cm+swapped)*.5]
for q in range(*((0,7090) if i==0 else (7090,n))):
 m=ix[y[q]];a,b=split(arr(rank,q),m);w=a[0,:,0].double().reciprocal()/len(m[0]);orig=(b[0]<a[0])&(b[2]<a[2]);res=[];oi=adjacent(b)
 for j in links[q,1:]:
  c,d=split(arr(rank,j),m);both=orig&(d[2]<c[2]);oj=adjacent(d);data=[]
  for k in [3,4,1]:
   fi=both&(b[k]>a[k]);fj=both&(d[k]>c[k]);data.extend([num(fi),num(fi&fj)]+block(both,fi,fj,oj)+block(both,fi,fj,oi))
  res.append(t.stack(data).reshape(3,8,-1)@w)
 rows.append(t.stack(res).cpu().numpy())
 if q%1000==0:print(q,round(time.monotonic()-start,1),flush=True)
np.savez_compressed('pair.npz',rows=rows);Path('pair.json').write_text(json.dumps(dict(sha=digest('pair.npz'),elapsed=time.monotonic()-start)))
