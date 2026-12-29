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
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
lam=t.jit.load(str(ck),map_location='cpu').state_dict()['logit_scale'].float().exp().item()
print('scale',lam);assert 1<lam<101
xy=t.cartesian_prod(t.arange(-3,4),t.arange(-3,4)).float().cuda()
t.manual_seed(42);coords=t.stack([xy,xy[t.randperm(49)]]).transpose(0,1).flatten(1)
xy2=coords.view(49,2,2).square().sum(-1)
def features(x):
 z=t.from_numpy(x).cuda();v=z[:,:-49].reshape(len(z),53,512);w=z[:,-49:]
 assert (w.sum(1)-1).abs().max()<1e-5 and (v.norm(dim=2)-1).abs().max()<1e-4
 return v[:,2],v[:,3],v[:,4:].contiguous(),w.contiguous()
def pair(q,bank):
 c,f,x,w=q;cp,fp,X,W=bank
 a=(x[0]@X.transpose(1,2))
 logits=a*lam+W[:,None,:].log()
 B=(logits.logsumexp(-1)*w).sum(-1)/lam
 rev=((a*lam+w[0,:,None].log()).logsumexp(-2)*W).sum(-1)/lam
 edge=logits.softmax(-1)*w[:,:,None]
 mu=(w@xy);V=xy-mu
 marginal=edge.sum(1);nu=(marginal@coords).reshape(-1,2,2)
 var=(marginal@xy2-nu.square().sum(-1)).clamp_min(1e-12)
 corr=((edge@coords).reshape(-1,49,2,2)*V[:,None,:]).sum((1,3))
 A=corr/(var*(w*V.square().sum(-1)).sum()).sqrt()
 return t.stack([cp@c[0],fp@f[0],A[:,0],A[:,1],B,rev,(a.amax(-1)*w).sum(-1)])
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
np.savez_compressed('ab576.npz',scores=ap,y=y,idx=idx,checks=checks,psha=m['psha'],qsha=m['qsha'],ref=cache['refsha'],scale=lam)
print('done',flush=True)
