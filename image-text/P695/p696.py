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

def interval(delta,mask):
 a=b=np.zeros((2,delta.shape[1]))
 for i in np.flatnonzero(np.ones(len(mask),bool)):
  z=delta[i]*mask[i];a,b=b,np.maximum(b,a+np.stack((-z,z)))
 return b

def ub(lo,hi,h,cap):
 j=np.arange(1,h.sum()+1,dtype=float)
 u=np.sort(np.searchsorted(np.sort(lo[~h]),hi[h],side='right'))
 v=np.sort(np.searchsorted(np.sort(hi[~h]),lo[h],side='left'))
 # Number strictly above the maximum, and number at least the minimum.
 early=j+len(lo)-h.sum()-u[::-1];late=j+len(lo)-h.sum()-v[::-1]
 m=(late<=cap).sum();n=(early<=cap).sum();assert m<=n and np.all(early<=late)
 return ((np.cumsum(j/early)/j)[max(0,m-1):n].max() if n else 0.,m,n)

def run(ref):
 if ref:
  B=post(G.flatten(0,1)).double();A=R[k::2].reshape(-1,512);Z=90*(A@T.T);D=Z.softmax(-1);S=D.double()@B.T;Y=np.arange(k,83,2).repeat(32);g=np.arange(1328)//16;limit=len(g)
 else:
  B=post(P[:N,0]);A=Q[:,0];Y=y;g=labs.numpy();limit=cut
 rows=[]
 for i,target in enumerate(Y):
  if ref:z,d,raw=Z[i],D[i],S[i].cpu()
  else:z=90*(A[i]@T.T);d=z.softmax(0);raw=(B@d).cpu()
  h=g==target;score=raw if ref else (raw+1)*.5;o=score.topk(limit).indices.numpy();hits=h[o];ap=(hits*hits.cumsum()/(1+np.arange(limit))).sum()/max(1,hits.sum())
  t0,id0=z.topk(32);gap=-np.diff(t0.cpu().numpy());delta=-np.diff(d[id0].double().cpu().numpy())[:,None]*np.diff(B[:,id0].double().T.cpu().numpy(),axis=0)
  r=[ap,hits.sum()]
  for eps in [.1,.05,0]:
   p,q=interval(delta,gap<=eps);x=raw.double().numpy();a,b=x-p-1.e-13,x+q+1.e-13
   if not ref:a,b=(a.astype('f4')+1)*.5,(b.astype('f4')+1)*.5
   hi,m,n=ub(a,b,h,limit);assert m<=hits.sum()<=n and ap<=hi+1.e-10;r.extend([hi,m,n,(gap<=eps).sum()])
  rows.append(r)
 print(ref,len(rows));return np.array(rows)
ref=run(True);pilot=run(False);np.savez_compressed('p696.npz',ref=ref,pilot=pilot,y=y,idx=idx);print('done')
