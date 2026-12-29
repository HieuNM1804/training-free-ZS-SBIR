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

def bounds(p,n,cap):
 p=np.sort(p);n=np.sort(n);l=np.arange(1,len(p)+1);a=l+n.searchsorted(p,'left');b=l+n.searchsorted(p,'right')
 low=np.searchsorted(b,cap,'right');high=np.searchsorted(a,cap,'right')
 if low==high:
  if not high:return [0.,0.]
  return [(l[:high]/b[:high]).mean(),(l[:high]/a[:high]).mean()]
 upper=(l[:high]/a[:high]).cumsum()/l[:high];mx=upper[max(low-1,0):].max()
 if low==0:return [0.,mx]
 m=np.arange(low,high+1)[:,None];z=l[:high];r=np.minimum(b[:high],cap-m+z)
 return [np.min(((z<=m)*z/r).sum(1)/m[:,0]),mx]
old=[];rows=[];sat=[];replay=[]
for c in (0,3):
 bank=post(P[:N,c]);ref=post(P[N:,c]);out=[]
 for i,q in enumerate(Q):
  a=post(q[0]);d=((bank@a).cpu()+1)*.5;r=((ref@a).cpu()+1)*.5
  cell=t.searchsorted((-r).sort().values,-d).numpy();h=labs==int(y[i]);target=h.numpy();m=getap(d[None],h)[0].numpy()
  if not c:old.append((cell,m));continue
  x,base=old[i];replay.append([base,m]);sat.append([[sum(u[target]==0),sum(u[~target]==0),target.sum()] for u in (x,cell)])
  obs=[]
  for pos,neg,ap in [(x,x,base),(cell,cell,m),(cell,x,None),(x,cell,None)]:
   b=np.array([bounds(pos[target],neg[~target],n) for n in [N,200]])
   assert (b[:,0]<=b[:,1]+1e-10).all()
   if ap is not None:assert (ap>=b[:,0]-1e-10).all() and (ap<=b[:,1]+1e-10).all()
   obs.append(b)
  rows.append(obs)
 del bank;t.cuda.empty_cache();print(c,flush=True)
np.savez_compressed('p686.npz',v=np.array(rows),sat=sat,ap=replay,y=y,idx=idx);print('done')
