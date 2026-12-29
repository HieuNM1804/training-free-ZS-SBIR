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
mask=t.arange(83,device='cuda')%2==k
x=(90*(r@txt.T)).log_softmax(-1).double();p=(90*(g@txt.T)).log_softmax(-1).double()
def src(z):return z[~mask].flatten(0,1).softmax(0).pow(1/3)
a,b,c=map(src,[x[:,:,0],x[:,:,1],p]);v=(a*b*c).sum(0)
sham=(a*b.roll(16,0)*c.roll(32,0)).sum(0);s=v.sort().values[sham.argsort().argsort()]
Q=x[mask].exp().mean(2);H=p[mask].exp();C=H.mean(1)
pos=Q*((H.sum(1,keepdim=True)-H)/15);neg=Q*((C.sum(0)-C)/(len(C)-1))[:,None]
R=t.stack([t.ones_like(v),v,s]);assert t.isfinite(R).all()
def weighted(z):return (z.mean(1)@R.T).cpu().numpy()
from scipy.stats import spearmanr
prob=neg.mean((0,1));rr=spearmanr(v.cpu().numpy(),prob.cpu().numpy()).statistic
np.savez_compressed('d604.npz',same=weighted(pos),wrong=weighted(neg),rho=rr,ids=np.arange(k,83,2),sums=R.sum(1).cpu().numpy())
print('done')
