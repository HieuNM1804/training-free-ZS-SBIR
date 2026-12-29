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

def top(c):
 a=post(P[:N,c]);v,u=a.topk(2);return v.double().log().cpu().numpy(),a.argmax(1).cpu().numpy()
u,a=top(0);w,b=top(3);dis=a!=b;Y=labs.numpy();V=np.c_[u,w];cal=np.log(1.25)
def match(z):
 pairs=[];used=np.zeros(N,bool)
 for label in np.unique(Y):
  x=np.flatnonzero((Y==label)&dis);y0=np.flatnonzero((Y==label)&~dis)
  diff=np.abs(z[x,None]-z[y0]).max(2);i,j=np.where(diff<=cal)
  for l in np.argsort(diff[i,j],kind='stable'):
   r,s=x[i[l]],y0[j[l]]
   if used[r] or used[s]:continue
   used[r]=used[s]=True;pairs.append((r,s))
 m,n=np.array(pairs).T;assert np.all(Y[m]==Y[n]) and len(set(np.r_[m,n]))==2*len(m)
 print(len(m),len(np.unique(Y[m])),flush=True);return np.stack([used&dis,used&~dis,used])
masks=t.from_numpy(np.r_[match(u),match(V)]);base=[]
rows=[];err=[]
for src,dest in [(0,0),(0,3),(3,0),(3,3)]:
 if src==dest:bank=post(P[:N,src])
 else:
  bank=t.empty(N,len(T),device='cuda')
  for i in range(0,N,128):
   x=P[i:min(i+128,N)];a=post(x[:,src]);b=post(x[:,dest]);values=a.sort(dim=1,descending=True).values
   ids=b.argsort(dim=1,descending=True,stable=True);h=t.zeros_like(a).scatter_(1,ids,values);bank[i:i+len(x)]=h
   err.append(t.stack([(h.gather(1,ids)-values).abs().max(),(h.sum(1)-1).abs().max()]))
 vals=[]
 for j,q in enumerate(Q):
  raw=(bank@post(q[0])).cpu();hit=labs==int(y[j]);sc=(raw+1)*.5
  if src==dest==0:base.append(sc)
  xx=t.cat([sc[None],t.where(masks,sc,base[j])]);vals.append(getap(xx,hit))
 rows.append(t.stack(vals));del bank;t.cuda.empty_cache();print(src,dest,flush=True)
np.savez_compressed('p689.npz',v=t.stack(rows).numpy(),d=dis,m=masks.numpy(),conf=V,labs=Y,err=t.stack(err).amax(0).cpu().numpy(),y=y,idx=idx);print('done')
