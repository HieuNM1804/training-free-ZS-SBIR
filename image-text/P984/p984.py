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



def one(x):
 q=t.from_numpy(x).view(6,512).cuda();return t.stack([q[3]@F.T,(post(q)@H.T)[3]]).cpu()
S=t.stack([one(x)for x in Q]);print('frozen')
a=np.load('p977.npz');b=np.load('p980b.npz');L=np.load('labels.npz');labs=L['p'];y=L['q'];C=len(set(y));group=np.load('p948.npz')['group'];out=[];err=[]
for side in [0,1]:
 use=group==side;lab=labs[use];N=len(lab);n=200 if k else N;rows=[]
 for j,s in enumerate(S):
  sc=((1+s[:,use])*.5).clamp(t.finfo(t.float32).eps,1);order=sc.topk(n).indices.numpy();pos=np.where(lab==y[j])[0];neg=np.where(lab!=y[j])[0];P0=len(pos);U=[];W=[];D=[]
  for g,o in zip(sc.numpy(),order):
   rank=np.full(N,n);rank[o]=np.arange(n);r=rank[pos];weight=(r<n)/((1.+r)*max(1,(r<n).sum()));counts=np.eye(C,dtype='int32')[lab[o]].cumsum(0)[r.clip(max=n-1)];counts[:,y[j]]=0;U.append(counts);W.append(weight)
   pp=np.sort(g[pos]);less=np.searchsorted(pp,g[neg]);le=np.searchsorted(pp,g[neg],side='right');D.append(np.bincount(lab[neg],(less+le)*.5,minlength=C)/(P0*len(neg)))
  a0,a1=U;w0,w1=W;common=(w0>0)&(w1>0);u0=w0@a0;u1=w1@a1
  err.extend([abs(u0-b['loss'][side,j,1]).max(),abs(u1-a['loss'][side,j,1]).max()]);net=(common*(w1+w0)*.5)@(a1-a0);scale=(common*(w1-w0)*.5)@(a1+a0);turn=(w1*~common)@a1-(w0*~common)@a0
  assert np.allclose(net+scale+turn,u1-u0,atol=1e-10,rtol=0)
  if j==0:
   for u,g in enumerate(sc.numpy()):
    raw=np.bincount(lab[neg],((g[neg,None]>g[pos])+.5*(g[neg,None]==g[pos])).mean(1),minlength=C)/len(neg);assert np.allclose(raw,D[u],atol=1e-10)
  rows.append(np.stack([net,scale,turn,D[1]-D[0]]))
 out.append(rows);print('half',side,'worst',max(err))
assert max(err)<1.e-8
np.savez_compressed('p984.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p977.npz'),visual=sha('p980b.npz'),parts=np.array(out,dtype='f4'),err=max(err),elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
