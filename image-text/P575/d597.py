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
txt,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)
r=t.from_numpy(read('ref')[:,:512].copy()).cuda().reshape(-1,16,2,512)
L=(r@txt.T)*90;L-=L.mean(-1,keepdim=True);a,b=L.unbind(2)
D=(a-b).square().mean(1)/4;v=D.mean(0);sham=(a-b.roll(1,1)).square().mean((0,1))/4
fake=v.sort().values[sham.argsort().argsort()];t.manual_seed(42)
shifts=t.stack([t.zeros_like(v),-v,-fake,-v[t.randperm(v.numel())],v]);assert t.isfinite(shifts).all()
photo=t.from_numpy(np.memmap(old/'posterior_p.bin',dtype='<f4',mode='c',shape=(N,32875))).cuda()
def pair(q,p):
 return ((q@txt.T)*90+shifts).softmax(-1)@p.T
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
np.savez_compressed('d597.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],ref=cache['refsha'],diagnostic=t.stack([D[0::2].mean(0),D[1::2].mean(0),v,sham]).cpu().numpy(),elapsed=time.time()-t0,peak=t.cuda.max_memory_allocated())
print('done',flush=True)
