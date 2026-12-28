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
cut=200
def offline(mat,u,v):
 pos=t.arange(1,201,device='cuda').float();labels=t.tensor(v,device='cuda');res=[]
 for j in range(0,len(u),128):
  x=t.from_numpy(mat[j:j+128].copy());order=((x+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut,sorted=True).indices.cuda()
  hit=(labels[order]==t.tensor(u[j:j+128,None],device='cuda')).float();h=hit.sum(1);num=((hit.cumsum(1)/pos)*hit).sum(1)
  res.append(t.stack([num/h.clamp_min(1),h],1).cpu().numpy())
 return np.concatenate(res)
ref=np.load('p568.npz' if k else 'p569.npz');assert np.array_equal(ref['q'],y) and np.array_equal(ref['p'],labs)
counts={}
for name,u,v in [('row',y,labs),('col',labs,y)]:
 a=np.stack([offline(z if name=='row' else z.T,u,v) for z in V]);e=abs(a[:,:,0]-ref[name]).max();print(name,e,flush=True);assert e<1e-6;counts[name]=a[:,:,1].astype('u1')
np.savez_compressed('p570.npz',**counts,q=y,p=labs);print('done',flush=True)
