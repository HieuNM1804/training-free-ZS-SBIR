import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
import time
start=time.time()
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
idx=meta['idx']
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha'])
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])



from scipy.spatial import cKDTree
A=t.from_numpy(V[:N,:512].copy()).cuda();G=t.empty_like(H)
for i in range(0,N,32):G[i:i+32]=post(A[i:i+32])
def one(x):
 q=t.from_numpy(x).view(6,512).cuda();p=post(q);s=p@H.T;o=p@G.T
 return t.stack([q[3]@F.T,s[3],q[0]@A.T,o[0],s[0],o[3]]).cpu()
S=t.stack([one(x)for x in Q]);assert S.isfinite().all();print('frozen')
a=np.load('p961.npz');src=np.load('p946.npz')['sources'];L=np.load('labels.npz');lab=L['p'];y=L['q'];rng=np.random.default_rng(42);stats=[];err=[];pairs=[];votes=[]
for j,X in enumerate(S):
 Z=((X+1)*.5).clamp(t.finfo(t.float32).eps,1);g=Z.numpy();order=Z[:3].topk(cut).indices.numpy();h=(lab[order]==y[j]);ap=(h*h.cumsum(1)/np.arange(1,cut+1)).sum(1)/h.sum(1).clip(min=1);err.append(abs(ap-a['ap'][j,[2,0,1]]).max());pos=np.flatnonzero(lab==y[j]);neg=lab!=y[j];ids=rng.choice(pos,min(64,len(pos)),replace=False);v,u=g[:2];x=X[0].numpy().astype(float)/.005;z=np.log(X[1].numpy().astype(float))/.05;rows=[];tri=[];win=[]
 for p in ids:
  c=np.flatnonzero(neg&(v>v[p])&(u<u[p]));b=np.flatnonzero(neg&(v<v[p])&(u>u[p]))
  if not c.size or not b.size:continue
  delta=lambda i:np.stack([x[i]-x[p],z[i]-z[p]],1)
  r,d=cKDTree(delta(c)).query(-delta(b),p=np.inf,distance_upper_bound=1.000000001);i=r.argmin()
  if r[i]>1:continue
  m,n=c[d[i]],b[i];tri.append([p,m,n]);rows.append([r[i],p==src[j],lab[m]==lab[n]]);win.append(np.sign(g[:,p,None]-g[:,[m,n]]))
 stats.append(np.sum(rows,0)if rows else [0.]*3);pairs.append(np.array(tri,dtype='uint16').reshape(-1,3));votes.append(np.array(win,dtype='int8').reshape(-1,6,2))
 if j%200==0:print(j,round(time.time()-start,3))
assert max(err)<1e-5,max(err)
np.savez_compressed('p998.npz',code=sha(__file__),ref=sha('p961.npz'),idx=idx,y=y,n=list(map(len,pairs)),pairs=np.concatenate(pairs),votes=np.concatenate(votes),stats=stats,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
