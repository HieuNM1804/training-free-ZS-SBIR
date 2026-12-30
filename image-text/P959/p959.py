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
start=time.time();S=[];M=[];I=[];C=[];gen=t.Generator(device='cuda').manual_seed(42);perm=t.randperm(len(T),generator=gen,device='cuda');inv=perm.argsort();J=t.arange(N,device='cuda')
for j,x in enumerate(Q):
 q=post(t.from_numpy(x).view(6,512).cuda());s=(q@H.T)[3];v=q[3];m,i=(v*H).max(1);h=inv[i];z=H@v[perm];c=z-H[J,i]*v[perm[i]]-H[J,h]*v[i]+H[J,h]*v[perm[i]]
 if j<2:
  for r in range(12):
   a=v[perm].clone();a[h[r]]=a[i[r]].clone();a[i[r]]=0;assert abs((H[r]@a)-c[r])<1e-6
 for l,o in zip((S,M,I,C),(s,m,i,c)):l.append(o.cpu())
 if j%250==0:print(j,time.time()-start)
S=t.stack(S);M=t.stack(M);I=t.stack(I);C=t.stack(C);elapsed=time.time()-start

base=np.load('p957.npz');assert np.array_equal(y,base['y']);res=[];mass=[];err=[];start=time.time()
for j in range(len(y)):
 s,m,i,c=[v[j].numpy() for v in (S,M,I,C)];right=labs.numpy()==y[j];r=((1+S[j])*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices.numpy();h=right[r];n=h.sum();rank=np.flatnonzero(h)+1;ap=(h.cumsum()[h]/rank).sum()/max(n,1);err.append(abs(ap-base['out'][j,k,0,0]));w=np.zeros_like(h,float);w[h]=1/(rank*max(n,1));o=np.lexsort((np.arange(cut),i[r]));g=i[r[o]];z=(~h[o]).cumsum();u=np.flatnonzero(np.r_[True,g[1:]!=g[:-1]]);same=z-np.repeat(z[u]-(~h[o[u]]),np.diff(np.r_[u,cut]));mass.append([ap,(w[o]*same).sum(),float(n==0),n]);v=np.zeros((2,3,3,3));D=np.stack([s-m,c],1).astype('f8');a=np.log(m.astype('f8'));R=np.argsort(-m,kind='stable');top=np.empty_like(R);top[R]=np.arange(N);pos=R[right[R]];neg=R[~right[R]][::-1]
 def add(p,b,t):
  if len(b)==0:return
  lo=np.searchsorted(a[b],a[p])-1;hi=np.searchsorted(a[b],a[p],side='right');l=b[lo.clip(0)];r=b[hi.clip(max=len(b)-1)];q=(lo>=0)&(hi<len(b))&(a[p]-a[l]<=.05)&(a[r]-a[p]<=.05);wt=(a[p]-a[l])/np.where(q,a[r]-a[l],1);margin=D[p]-D[l]-wt[:,None]*(D[r]-D[l]);
  for h0 in [0,1]:
   mask=q if h0 else q&(top[p]<200);v[h0,t,0]+=np.r_[mask.sum(),np.sign(margin[mask]).sum(0)]
   for side,ix in enumerate((lo+1,hi-1),1):
    k0=b[ix.clip(0,len(b)-1)];good=(a[p]==a[k0])&((top[p]<200) if not h0 else True);v[h0,t,side]+=np.r_[good.sum(),np.sign(D[p[good]]-D[k0[good]]).sum(0)]
 for t0 in np.unique(i[pos]):
  p=pos[i[pos]==t0];b=i[neg]==t0;add(p,neg[b],0);add(p,neg[~b],1)
 add(pos,neg,2);res.append(v)
assert max(err)<1e-5
np.savez_compressed('p959.npz',code=sha(__file__),ref=sha('p957.npz'),idx=idx,y=y,res=res,mass=mass,err=err,build=elapsed,analysis=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
