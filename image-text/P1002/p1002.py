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
b=np.load('p1001.npz');lab=np.load('labels.npz')['p'];y=b['y'];rows=[];errors=[];checks=[];assert np.array_equal(idx,b['idx'])
for j,X in enumerate(S):
 Z=((X+1)*.5).clamp(t.finfo(t.float32).eps,1);order=Z.topk(cut).indices.numpy();g=Z.cuda();neg=np.flatnonzero(lab!=y[j]);G=g[:,neg];rr=[]
 for i in (0,1):
  o=order[i];p=o[lab[o]==y[j]];r=np.flatnonzero(lab[o]==y[j])+1;h=len(p);w=1./(r*max(1,h));rank=np.full(N,cut+1);rank[o]=np.arange(1,cut+1);errors.append(abs((np.arange(1,h+1)/r).sum()/max(h,1)-b['rows'][j,i]));R=t.from_numpy(rank[neg]).cuda();parts=[]
  for l in range(0,h,128):
   a=g[:,p[l:l+128],None];x=G[i]>a[i];eq=(G[i]==a[i])&(R<t.from_numpy(r[l:l+128,None]).cuda());u=G[1-i];v=a[1-i];d=x&(u<v);parts.append(t.stack([f.sum(1) for f in (x,eq,d,x&(u>v),x&(u==v))]+[(d&(G[z]<a[z])).sum(1)+.5*(d&(G[z]==a[z])).sum(1) for z in [2,3,4,5]],1))
  A=t.cat(parts).cpu().numpy() if h else np.empty((0,9));assert np.all(A[:,0]==A[:,2:5].sum(1));assert abs(w@(A[:,0]+A[:,1])+(h==0)+b['rows'][j,i]-1)<1.e-8
  if j in (0,len(y)-1):
   U=Z.numpy();cnt=0
   for f in p:cnt+=np.count_nonzero((U[i,neg]>U[i,f])&(U[1-i,neg]<U[1-i,f]))
   assert cnt==A[:,2].sum();checks.append(cnt)
  rr.append(np.r_[h,w@A,A.sum(0)])
 rows.append(rr)
 if j%200==0:print(j,time.time()-start)
assert max(errors)<1e-8
np.savez_compressed('p1002.npz',code=sha(__file__),ref=sha('p1001.npz'),idx=idx,y=y,stats=rows,checks=checks,err=errors,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
