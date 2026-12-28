from factor558 import EXPECTED,evaluate
from pathlib import Path
import torch as t,numpy as np,json,sys,time
k=int(sys.argv[1]);m=EXPECTED[k];m.pop('idx');meta=json.loads(Path('encoded.json').read_bytes());assert all(m[a]==meta[a] for a in m)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
N=m['n'];cut=200 if k else N
def read(a,n):return t.from_numpy(np.memmap('posterior_'+a+'.bin','<f4','c',shape=(n,32875)))
def gap(a):
 v,i=a.topk(2);return v[...,0]-v[...,1],i[...,0]
p=read('p',N).cuda();dp,ip=gap(p);Q=read('q',m['nq']);V=np.empty((3,len(Q),N),dtype='f4')
start=time.time()
for i,q in enumerate(Q):
 q=q.cuda();dq,iq=gap(q);s=q@p.T
 V[:,i]=t.stack([s,(s-p[:,iq]*dq)/(1-dq),(s-q[ip]*dp)/(1-dp)]).clamp_min(0).cpu().numpy()
 if i%3000==0:print('score',i,time.time()-start,flush=True)
V.setflags(write=False)
g=np.load('eval.npz');y=g['q'];labs=g['p'];assert np.isfinite(V).all()
ref=np.load('p567.npz');assert np.array_equal(y,ref['y'])
def offline(mat,u,v):
 pos=t.arange(1,cut+1,device='cuda').float();labels=t.tensor(v,device='cuda');res=[]
 for j in range(0,len(u),128):
  x=t.from_numpy(mat[j:j+128].copy());order=((x+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut,sorted=True).indices.cuda()
  hit=(labels[order]==t.tensor(u[j:j+128,None],device='cuda')).float()
  res.append(((hit.cumsum(1)/pos*hit).sum(1)/hit.sum(1).clamp_min(1)).cpu().numpy())
 return np.concatenate(res)
ref568=np.load('p568.npz');assert np.array_equal(ref568['q'],y) and np.array_equal(ref568['p'],labs)
check=offline(V[0],y,labs);drift=abs(check-ref568['row'][0]);print('drift',drift.max(),flush=True);assert drift.max()<2.e-5
cut=N if k else 200
row=np.stack([offline(z,y,labs) for z in V]);print('rows complete',flush=True)
cut=len(y) if k else 200
col=np.stack([offline(z.T,labs,y) for z in V]);np.savez_compressed('p569.npz',row=row,col=col,q=y,p=labs,check=drift.max());print('done',flush=True)
