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
def summary(tot,h):
 n=len(h);r=t.arange(1,n+1,dtype=t.double);c=h.double().cumsum(0);m=c[-1].clamp_min(1);num=h.double()@ (c/r);tri=c*(c+1)/2;term=tri/(r*(r+1));edge=tri[-1]/(n+1);assert abs(term.sum()+edge-num)<1e-8
 b=[0,1,5,16,50,200,n];parts=t.stack([term[a:v].sum() for a,v in zip(b,b[1:])]+[edge]);return t.cat([t.stack([num/m,m,num,c[-1],c.sum()]),parts]),c
for a,b in [(0,0),(1,0),(0,3)]:
 gallery=post(P[:N,b]);rec=[]
 for i,q in enumerate(Q):
  raw=(gallery@post(q[a])).cpu();s=(raw+1)*.5;target=labs==int(y[i]);row=[];h0=[]
  for j,n in enumerate([N,200]):
   ids=s.topk(n).indices;h=target[ids];z,c=summary(target.sum(),h);h0.append(c[:200]);d=c[:200]-(base[i][j] if a+b else c[:200]);row.append(t.cat([z,d.min()[None],d.max()[None]]))
   if n==cut and i in (0,len(y)-1):
    test=metrics.evaluate_batch([(raw,int(y[i]))],labs,200 if k else 0,200 if k else 100);checks.append(abs(float(test[0,0])-z[0].item()))
  if not a+b:base.append(h0)
  rec.append(t.stack(row))
 vals.append(t.stack(rec));del gallery;t.cuda.empty_cache();print(a,b,flush=True)
assert max(checks)<2.e-5
np.savez_compressed('p683.npz',v=t.stack(vals).cpu().numpy(),y=y,idx=idx,checks=checks);print('done')
