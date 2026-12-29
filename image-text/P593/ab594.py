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
txt=t.load(root.parent/'abd575a'/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
def features(x):
 v=t.from_numpy(x.copy()).cuda();check=(v[:,-2:]-.965925826289).abs().max().item()
 assert check<1e-5,check
 a=v[:,:-3].reshape(len(v),6,512);assert (a.norm(dim=2)-1).abs().max()<2.e-5
 V=a[:,:3].contiguous();ang=(V*V[:,0:1]).sum(2).clamp(-1,1).acos().rad2deg()[:,1:]
 return ((a[:,3:].contiguous()@txt.T)*90).softmax(-1),V,ang.cpu()
comb=['FP_text','toward_q','toward_p','away_q','away_p','Route_cos','Rtoward_q','Rtoward_p','Raway_q','Raway_p']
def pair(q,b):
 return t.stack([b[h][:,j]@q[h][0,i]for h in (0,1)for i,j in [(0,0),(1,0),(0,1),(2,0),(0,2)]])
parts=[]
for j in range(0,N,64):
 v=features(P[j:j+64]);
 if not j:bank=tuple(t.empty((N,*a.shape[1:]),dtype=a.dtype,device=a.device)for a in v)
 for a,b in zip(bank,v):a[j:j+len(b)].copy_(b)
def evaluate(scores,labels,truth,cut):
    # Same column ordering and CPU topk as P554.
    assert t.isfinite(scores).all() and scores.min()>=-1.00001 and scores.max()<=1.00001
    kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.)
    order=kd.topk(cut,sorted=True).indices
    rel=(labels[order]==truth).float()
    ap=(rel.cumsum(1)/t.arange(1,cut+1).float()*rel).sum(1)/rel.sum(1).clamp_min(1)
    return t.stack([ap,rel[:,:200].mean(1),rel[:,0]])

angles=[];ap=[];checks=[];t0=time.time()
for i,j in enumerate(idx):
 q=features(Q[i:i+1]);angles.append(q[2][0].numpy());scores=pair(q,bank).cpu();rec=evaluate(scores,labs,int(y[i]),cut)
 if i in [0,len(idx)-1]:
  actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
  checks.extend([(actual[:,0]-rec[0]).abs().max().item(),(scores[:,::119]-pair(q,features(P[::119])).cpu()).abs().max().item()]);print('checks',checks);assert max(checks)<2e-5
 ap.append(rec.numpy())
 if i%200==0:print(i,round(time.time()-t0,2),flush=True)
np.savez_compressed('ab594.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],comb=comb,qangle=angles,pangle=bank[2].numpy(),peak=t.cuda.max_memory_allocated(),elapsed=time.time()-t0)
print('done',flush=True)
