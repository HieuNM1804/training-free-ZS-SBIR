"""P436. Labels for evaluation only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
import torch.nn.functional as F
assert T.shape==(32875,512) and abs(T.norm(dim=1)-1).max()<1e-5 and m['beta']==90
H=t.empty((len(T),len(T)),device='cuda');checks=[]
for lo in range(0,len(T),512):
 g0=T[lo:lo+512]@T.T
 H[lo:lo+512]=t.exp(90*(t.sqrt((2+2*g0).clamp(0,4))-2))
H.fill_diagonal_(0);nearval,near=H.max(1);deg=1+H.sum(1);err=(H[:512]-H[:,:512].T).abs().max().item();assert err<1.e-5
p=t.randperm(len(T),generator=t.Generator().manual_seed(42)).cuda();inv=p.argsort()
def infer(x):
 assert x.shape==(1,512)
 q=(90*(x.expand(23,-1).contiguous()@T.T)[:1]).softmax(1)[0]
 rhs=t.stack([q,q[p],q/deg]);u,r,c=(H@rhs.T).T
 out=t.stack([q,q+u,q+r[inv],u,q/deg+c,q*deg,q])
 checks.append(t.stack([u.sum(),r.sum(),(out[4].sum()-1).abs(),(out[1].sum()-out[5].sum()).abs()]).cpu().numpy())
 out[1:6]=F.normalize(out[1:6],p=1,dim=1);return out
start=time.time();raw=[];ties=[]
ref=np.load('p436.npz')['scores'][:,k,:];assert len(ref)==n
for i,x in enumerate(X):
 mat=infer(x[:1]);dots=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7];kd=((dots+1.)*.5).clamp(t.finfo(t.float32).eps,1.)
 def evalap(v):
  cut=200 if k else N;rank=v.topk(cut,sorted=True);rel=(g[rank.indices]==int(y[i])).float();hit=rel.cumsum(1)*rel/t.arange(1,cut+1).float()
  return (hit.sum(1)/rel.sum(1).clamp_min(1)).numpy(),(rank.values.diff(dim=1)==0).sum(1).numpy()
 a,b=evalap(kd);c,d=evalap(dots)
 raw.append([a,c]);ties.append([b,d])
 if i%250==0:print(i,flush=True)
assert np.max(abs(np.array(raw)[:,0]-ref))<2e-6
np.savez_compressed('round436.npz',raw=raw,ties=ties,y=y);print('done',time.time()-start,flush=True)
