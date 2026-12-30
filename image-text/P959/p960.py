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
start=time.time();S=[];I=[];VQ=[]
for x in Q:
 v=post(t.from_numpy(x).view(6,512).cuda());S.append((v@H.T)[3].cpu());I.append((v[3]*H).argmax(1).cpu());VQ.append(v[3].cpu())
print('frozen',time.time()-start);elapsed=time.time()-start;base=np.load('p959.npz');rng=np.random.default_rng(42);stats=[];errs=[];labs=labs.numpy();A=H.cpu().numpy();del H
for j,(s,i,q) in enumerate(zip(S,I,VQ)):
 g=((s+1)*.5).clamp(t.finfo(t.float32).eps,1);r=g.topk(cut).indices.numpy();h=labs[r]==y[j];rank=np.flatnonzero(h)+1;ap=(h.cumsum()[h]/rank).sum()/max(1,len(rank));errs.append(abs(ap-base['mass'][j,0]));p=r[h];b=np.flatnonzero(labs!=y[j]);b=b[np.argsort(-s.numpy()[b])];o=-g.numpy()[b];a=np.searchsorted(o,-g.numpy()[p]);mass=a/(rank*max(1,len(rank)));loss=mass.sum();out=np.zeros((4,6));
 if loss>0:
  ix=rng.choice(len(p),4096,p=mass/loss);u=p[ix];z=b[rng.integers(a[ix])];v=-np.log(s.numpy()[b].astype('f8'));w=-np.log(s.numpy()[u].astype('f8'));target=2*w+np.log(s.numpy()[z].astype('f8'));l=np.searchsorted(o,-g.numpy()[u],side='right');t0=np.maximum(l,np.searchsorted(v,target));l0=np.maximum(l,t0-1).clip(max=len(b)-1);t0=t0.clip(max=len(b)-1);m=np.where(abs(v[l0]-target)<abs(v[t0]-target),l0,t0);ok=(l<len(b))&(abs(v[m]-target)<=.05)
  ii=i.numpy();qq=q.numpy()
  def signature(win,lose):
   x=ii[win];y0=ii[lose];a0=qq[x]>qq[y0];b0=A[win,x]>A[win,y0];d0=x!=y0
   return np.stack([d0,d0&a0&b0,d0&a0&~b0,d0&~a0&b0,d0&~a0&~b0,d0&(A[lose,x]>A[lose,y0])],1)
  inc=signature(z,u);ctrl=signature(u,b[m]);v0=ok&inc[:,0]&ctrl[:,0]
  assert np.all(g.numpy()[z]>g.numpy()[u]) and np.all(g.numpy()[u[ok]]>g.numpy()[b[m[ok]]])
  for kk,(rows,select) in enumerate([(inc,np.ones(len(u),bool)),(inc,v0),(ctrl,v0),(ctrl,ok)]):out[kk]=loss*rows[select].sum(0)/len(u)
 stats.append(np.r_[ap,loss,1-ap-loss,float(not len(rank)),out.ravel()])
assert max(errs)<2e-6
np.savez_compressed('p960.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p959.npz'),stats=stats,err=errs,build=elapsed,analysis=time.time()-start-elapsed,peak=t.cuda.max_memory_allocated());print('done')
