import numpy as np,sys,json,time,torch as t
import torch.nn.functional as F
from tf_sbir import metrics
from pathlib import Path
root=Path(__file__).resolve().parent
k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((root/'expected.json').read_text())[k];idx=m.pop('idx');N=m['n'];cut=200 if k else N
old=root.parent/'wrong308a'/str(k);ref=json.loads((old/'encoded.json').read_text());assert all(m[j]==ref[j] for j in m)
g=np.load(old/'eval.npz');labs=t.from_numpy(g['p']).long();y=g['q'][idx]
for tries in range(600):
 if Path('cache.json').exists():break
 time.sleep(1)
cache=json.loads(Path('cache.json').read_text());assert cache['Q']==len(idx) and cache['N']==N
read=lambda f:np.memmap(f+'.bin',dtype='<f4',mode='c').reshape(-1,cache['width'])
Q=read('q');P=read('p')
vec=lambda x:t.from_numpy(x[:512]).cuda()
r=t.from_numpy(read('ref')[:,:512].copy()).cuda().double().reshape(-1,16,2,512)
mu=r.mean((0,1,2));r=r-mu
X=r.reshape(-1,512);U=t.linalg.eigh(X.T@X)[1]
a,b=(r@U).unbind(2)
def reliability(x,y):
 z=(2*(x*y).sum(0)/(x.square()+y.square()).sum(0).clamp_min(1.e-14)).clamp(0,1)
 return z
t.manual_seed(42);aa=a.flatten(0,1);bb=b.flatten(0,1)
z=reliability(aa,bb);sham=reliability(aa,b.roll(1,1).flatten(0,1))
def build(u):return ((U*u)@U.T).float()
M=build(z);S=build(z.sort().values[sham.argsort(stable=True).argsort()]);R=build(z.sort().values);mu=mu.float()
print('check',z.shape,z.min().item(),z.max().item(),(U.T@U-t.eye(512,device=U.device)).abs().max().item())
for op in [M,S,R]:print('max deviation',float((t.linalg.eigvalsh(op.double())-z.sort().values).abs().max()), float(op.trace()),float(z.sum()),float((op-op.T).abs().max()))
assert all((t.linalg.eigvalsh(op.double())-z.sort().values).abs().max()<1e-4 for op in (M,S,R))
txt,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)
photo=t.from_numpy(np.memmap(old/'posterior_p.bin',dtype='<f4',mode='c',shape=(N,32875))).cuda()
def pair(q,p):
 rows=t.stack((q,F.normalize((q-mu)@M+mu,dim=0),F.normalize((q-mu)@S+mu,dim=0),F.normalize((q-mu)@R+mu,dim=0)))
 return ((rows@txt.T)*90).softmax(-1)@p.T
def evaluate(scores,labels,truth,cut):
    # Same column ordering and CPU topk as P554.
    assert t.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.00001
    kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.)
    order=kd.topk(cut,sorted=True).indices
    rel=(labels[order]==truth).float()
    ap=(rel.cumsum(1)/t.arange(1,cut+1).float()*rel).sum(1)/rel.sum(1).clamp_min(1)
    return t.stack([ap,rel[:,:200].mean(1),rel[:,0]])

ap=[];checks=[];t0=time.time()
for i,j in enumerate(idx):
 q=vec(Q[i]);scores=pair(q,photo).cpu();rec=evaluate(scores,labs,int(y[i]),cut)
 if i in [0,len(idx)-1]:
  actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
  checks.extend([(actual[:,0]-rec[0]).abs().max().item(),(scores[:,::119]-pair(q,photo[::119]).cpu()).abs().max().item()]);assert max(checks)<2e-5
 ap.append(rec.numpy())
 if i%200==0:print(i,round(time.time()-t0,2),flush=True)
np.savez_compressed('d579v.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],ref=cache['refsha'],sham=sham.cpu().numpy(),spectrum=z.cpu().numpy())
print('done',flush=True)
