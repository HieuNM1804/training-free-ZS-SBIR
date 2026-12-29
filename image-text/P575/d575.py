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
def filt(diff):
 c=diff.T@diff
 return t.linalg.inv(t.eye(512,device=c.device)+c/c.diag().mean())
r=t.from_numpy(read('ref')[:,:512].copy()).cuda().view(-1,16,2,512)
a,b=r.unbind(2);M=filt((a-b).flatten(0,1));S=filt((a-b.roll(1,1)).flatten(0,1))
t.manual_seed(42);u=t.linalg.qr(t.randn_like(M))[0];R=u@M@u.T
txt,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)
photo=t.from_numpy(np.memmap(old/'posterior_p.bin',dtype='<f4',mode='c',shape=(N,32875))).cuda()
def pair(q,p):
 rows=t.stack((q,F.normalize(q@M,dim=0),F.normalize(q@S,dim=0),F.normalize(q@R,dim=0)))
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
np.savez_compressed('d575.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],ref=cache['refsha'],spectrum=t.linalg.eigvalsh(M).cpu().numpy())
print('done',flush=True)
