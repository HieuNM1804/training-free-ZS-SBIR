import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
Q=load('q');base=[];vals=[];checks=[]

def getap(x,tgt):
 rows=[]
 for n in (N,200):
  o=x.topk(n).indices;hits=tgt[o].double();rows.append(((hits.cumsum(1)*hits)/t.arange(1,n+1)).sum(1)/hits.sum(1).clamp_min(1))
 return t.stack(rows,1)
old=[]
for c in (0,3):
 bank=post(P[:N,c]);ref=post(P[N:,c]);out=[]
 for i,q in enumerate(Q):
  a=post(q[0]);d=(bank@a).cpu();r=(ref@a).cpu().double().log();qt=t.quantile(r,t.tensor([.5,.95,.99],dtype=t.double));assert d.min()>0
  if not c:old.append((d,qt));continue
  x,m=old[i];target=labs==int(y[i]);sh=t.cat([t.zeros(1),m-qt]);u=x.double().log();v=d.double().log();w=v+sh[:,None];pair=t.stack([x,d]);z=(pair+1)*.5
  kd=getap(t.cat([z,t.where(target,z[1],z[0])[None],t.where(target,z[0],z[1])[None]]),target)
  mixed=t.cat([t.stack([u,v]),t.where(target,w,u),t.where(target,u,w)])
  out.append(t.cat([kd,getap(mixed,target)]));checks.append(sh)
 del bank;t.cuda.empty_cache();print(c,flush=True)
np.savez_compressed('p685.npz',v=t.stack(out).numpy(),y=y,idx=idx,sh=t.stack(checks).numpy());print('done')
