import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])

import time
start=time.time();L=len(T);near=[]
for j in range(0,L,512):
 sim=T[j:j+512]@T.T;sim[:,j:].fill_diagonal_(-2);near.append(sim.argmax(1).cpu())
E=t.cat(near).numpy();assert np.all(E!=np.arange(L));par=list(range(L))
def find(i):
 while i!=par[i]:par[i]=par[par[i]];i=par[i]
 return i
for j,x in enumerate(E):par[find(int(x))]=find(j)
rng=np.random.default_rng(42);groups=np.array([find(i)for i in range(L)]);mask=rng.integers(2,size=L)[groups];assert np.array_equal(mask,mask[E]);rand=rng.permutation(mask)
normalize=lambda h:t.nn.functional.normalize(h,dim=-1)
frames=[]
for j in [mask,rand]:
 for side in (0,1):
  tok=t.from_numpy(np.flatnonzero(j==side)).cuda();B=T[tok];B=B-B.mean(0);frames.append((tok,B))
perm=t.from_numpy(rng.permutation(len(frames[1][0]))).cuda();frames.append((frames[1][0],frames[1][1][perm]))
def project(v):return [normalize(v.index_select(1,i)@b) for i,b in frames]
U=[t.cat(a)for a in zip(*(project(h)for h in H.split(64)))];native=t.from_numpy(V[:N,:512].copy()).cuda();built=time.time()-start;S=[]
for j,x in enumerate(Q):
 h=t.from_numpy(x).view(6,512).cuda();v=post(h);s=(v@H.T)[3];z=project(v[3:4]);scores=[s,h[0]@native.T,h[3]@F.T]
 for a,b in [(0,1),(1,0),(0,4),(4,0),(2,3),(3,2)]:scores.append((z[a]@U[b].T)[0])
 for a,b in frames[:2]:
  p=t.zeros_like(v[3]);p[a]=v[3,a];scores.append(p@H.T)
 S.append(t.stack(scores).cpu())
 if j%400==0:print('query',j)
S=t.stack(S);assert S.isfinite().all();elapsed=time.time()-start-built
base=np.load('p931b.npz');assert np.array_equal(idx,base['idx']);A=[];O=[];R=[];err=[]
def bracket(s,c):
 g=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.);ix=g.topk(N).indices;hit=labs[ix]==c;p=ix[:cut][hit[:cut]];b=ix[~hit];j=t.searchsorted(-g[b],-g[p])-1;l=t.searchsorted(-g[b],-g[p],right=True);h=(j>=0)&(l<len(b));u=b[j.clamp_min(0)];v=b[l.clamp_max(len(b)-1)];a=s[p].log();r=s[u].log();z=s[v].log();h=h&(r-a<=.05)&(a-z<=.05)&(r>a)&(a>z)
 if not h.any():return [-1,-1,-1,0.,0.,0.]
 i=t.where(h)[0][0];return [int(p[i]),int(u[i]),int(v[i]),a[i].item(),r[i].item(),z[i].item()]
for j,x in enumerate(S):
 c=int(y[j]);ap=evaluate(x,c)[0];A.append(ap.numpy());r=[bracket(x[h],c)for h in [0,9,10]];R.append(r);O.append([x[:,a[:3]].T.numpy() for a in r]);
 if j in (0,len(S)-1):
  kd=metrics.evaluate_batch([(v,c) for v in x],labs,200 if k else 0,200 if k else 100);err.append(float(abs(kd[:,0]-ap).max()))
assert max(err)<2e-5 and np.array_equal(np.array(A)[:,0],base['ap'][:,3]) and np.array_equal(np.array(R)[:,0],base['R'][:,0])
np.savez_compressed('p961.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p931b.npz'),groups=groups,mask=mask,rand=rand,near=E,ap=A,R=R,O=O,elapsed=elapsed,built=built,err=err,peak=t.cuda.max_memory_allocated());print('done')
