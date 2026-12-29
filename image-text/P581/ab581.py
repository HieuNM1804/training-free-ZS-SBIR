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
def features(x):
 z=t.from_numpy(x[:,:5*512].copy()).cuda().reshape(-1,5,512)
 assert (z.norm(dim=-1)-1).abs().max()<1e-4
 assert (z[:,0]-z[:,4]).abs().max()<1e-5
 return z.transpose(0,1).contiguous()
comb=[(0,0),(1,0),(2,0),(3,0),(0,1),(0,2),(0,3),(1,1),(2,2),(3,3)]
def pair(q,bank):
 return t.stack([bank[j]@q[i,0]for i,j in comb])
bank=features(P)
def evaluate(scores,labels,truth,cut):
    # Same column ordering and CPU topk as P554.
    assert t.isfinite(scores).all() and scores.min()>=-1.00001 and scores.max()<=1.00001
    kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.)
    order=kd.topk(cut,sorted=True).indices
    rel=(labels[order]==truth).float()
    ap=(rel.cumsum(1)/t.arange(1,cut+1).float()*rel).sum(1)/rel.sum(1).clamp_min(1)
    return t.stack([ap,rel[:,:200].mean(1),rel[:,0]])

ap=[];checks=[];t0=time.time()
for i,j in enumerate(idx):
 q=features(Q[i:i+1]);scores=pair(q,bank).cpu();rec=evaluate(scores,labs,int(y[i]),cut)
 if i in [0,len(idx)-1]:
  actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
  checks.extend([(actual[:,0]-rec[0]).abs().max().item(),(scores[:,::119]-pair(q,features(P[::119])).cpu()).abs().max().item()]);print('checks',checks);assert max(checks)<2e-5
 ap.append(rec.numpy())
 if i%200==0:print(i,round(time.time()-t0,2),flush=True)
np.savez_compressed('ab581.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],comb=comb,peak=t.cuda.max_memory_allocated(),elapsed=time.time()-t0)
print('done',flush=True)
