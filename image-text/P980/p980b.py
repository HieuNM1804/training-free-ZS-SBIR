import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
import time
start=time.time()
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
idx=meta['idx']
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha'])
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda()
native=t.from_numpy(V[:N,:512].copy()).cuda()
def score_one(x):
 q=t.from_numpy(x).view(6,512).cuda();return t.stack([q[0]@native.T,q[3]@F.T]).cpu()
S=t.stack([score_one(x) for x in Q]);assert S.isfinite().all();print('visual scores frozen')
info=np.load('labels.npz');labs=t.from_numpy(info['p']);y=info['q'];assert np.array_equal(y,cap['y']);C=len(np.unique(y))
a=np.load('p948.npz');group=a['group'];prior=np.load('p977.npz');assert np.array_equal(idx,prior['idx']) and np.array_equal(idx,a['idx']);P=[];L=[];B=[];test=[]
for side in [0,1]:
 keep=group==side;lab=labs[keep];P.append(t.bincount(lab).numpy());n=200 if k else len(lab);d=[];ap=[]
 for j,x in enumerate(S):
  z=x[:,keep];r=((1+z)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;g=lab[r];h=(g==int(y[j])).double();c=h.sum(1,True).clamp_min(1);r=t.arange(1,n+1);b=(h.cumsum(1)*h/r).sum(1)/c[:,0];w=(h/r/c).flip(1).cumsum(1).flip(1)*(1-h);l=t.zeros(2,C,dtype=t.float64).scatter_add_(1,g.long(),w);assert (l.sum(1)+b-(h.sum(1)>0).double()).abs().max()<1e-8;d.append(l.numpy());ap.append(b.numpy())
  if j in (0,len(y)-1):
   kd=metrics.evaluate_batch([(v,int(y[j])) for v in z],lab,200 if k else 0,200 if k else 100);test.append(float(abs(kd[:,0]-b).max()))
 L.append(d);B.append(ap)
assert max(test)<2e-5
assert np.array_equal(P,prior['prev'])
u=np.load('p961.npz');full=[]
for j,x in enumerate(S):
 r=((x+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;g=labs[r];h=(g==int(y[j])).float();full.append(((h.cumsum(1)*h/t.arange(1,cut+1)).sum(1)/h.sum(1).clamp_min(1)).numpy())
assert np.array_equal(full,u['ap'][:,1:3])
np.savez_compressed('p980b.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p977.npz'),origin=sha('p961.npz'),full=full,loss=L,ap=B,err=test,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
