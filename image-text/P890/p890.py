import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
a=np.load('p881.npz');ids=a['ids'];assert str(a['ref'])==cache['refsha'] and str(a['features'])==hashlib.sha256(Path('third881.bin').read_bytes()).hexdigest()
R=load('ref').reshape(1328,2,4,512)[ids];G=t.from_numpy(np.fromfile('third881.bin','<f4').reshape(-1,4,512)).cuda();assert len(G)==len(R)
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);V=t.cat([R,G[:,None]],1)[:,:,[2,1,0]];P=load('p')[N:,0];assert len(P)==1328
post=lambda a:(90*(a@T.T)).softmax(-1)
H=post(P);import torch.nn.functional as F
w=t.from_numpy(np.load('p888.npz')['hi'].reshape(3,1328)).double();out=[];ap=[];checks=[];lab=t.arange(1328)//16;idx=t.arange(1,1329).double()
def swap(x,y):return t.empty_like(x).scatter_(0,x.argsort(descending=True,stable=True),y.sort(descending=True).values)
for row,q in zip(ids,V):
 for j in q:
  u,v,f=post(j);p=t.stack([u,swap(v,u),swap(u,v),v,f]);assert (p.sum(1)-1).abs().max()<2e-5
  s=(p@H.T).cpu();ix=((1+s)*.5).topk(1328).indices;gt=int(row//16);hit=(lab[ix]==gt).double();a0=((hit*hit.cumsum(1)/idx).sum(1)/16)
  rem=(hit/idx).flip(1).cumsum(1).flip(1)/16;lost=(1-hit)*rem;assert (1-a0-lost.sum(1)).abs().max()<1e-9
  out.append((w[:,ix]*lost).sum(-1).numpy());ap.append(a0.numpy())
  if len(ap)%200==1:
   kd=metrics.evaluate_batch([(x,gt)for x in s],lab,0,100)[:,0];checks.append(float(abs(kd-a0).max()));assert max(checks)<2e-5
np.savez_compressed('p890.npz',ids=ids,loss=np.array(out).reshape(-1,3,3,5),ap=np.array(ap).reshape(-1,3,5),checks=checks,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),group=hashlib.sha256(Path('p888.npz').read_bytes()).hexdigest());print('done')
