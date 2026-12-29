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
r=t.from_numpy(read('ref')[:,:512].copy()).cuda().view(83,16,2,512)
g=t.empty(83,16,512,device='cuda')
for h in (0,1):
 u=np.memmap(root/str(h)/'refs585.bin',dtype='<f4',mode='c').reshape(-1,16,cache['width'])
 g[h::2]=t.from_numpy(u[:,:,:512].copy()).cuda()
def measure(V):return (90*(V@txt.T)).log_softmax(-1).flatten(0,1).softmax(0).pow(1/3)
a,b,c=[z.double() for z in map(measure,[r[:,:,0],r[:,:,1],g])]
chance=a.sum(0)*b.mean(0)*c.mean(0)
def score(o):return t.where(chance<1-1e-5,((o-chance)/(1-chance)).clamp(0,1),0.)
raw=(a*b*c).sum(0);v=score(raw)
def roll(x,n):return x.reshape(83,16,-1).roll(n,1).flatten(0,1)
fake=score((a*roll(b,1)*roll(c,2)).sum(0))
def match(x):return v.sort().values[x.argsort(stable=True).argsort()]
R=t.stack([t.ones_like(v),v,match(fake),match(raw)]).float();assert t.isfinite(R).all() and R[1].sum()>0
photo=t.from_numpy(np.memmap(old/'posterior_p.bin',dtype='<f4',mode='c',shape=(N,32875))).cuda()
def pair(q,p):
 rows=(90*(q@txt.T)).softmax(0)*R
 return (rows/rows.sum(1,keepdim=True))@p.T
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
np.savez_compressed('d605.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],ref=cache['refsha'],peak=t.cuda.max_memory_allocated(),elapsed=time.time()-t0,zeros=int((v==0).sum()),stats=R.quantile(t.tensor([0.,.5,1.],device=v.device),dim=1).cpu().numpy())
print('done',flush=True)
