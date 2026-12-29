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
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])


Q=load('q');B=post(P[:N,0]);W=t.stack([post(q[0]).topk(32).indices for q in Q]);rows=[];checks=[]
def prob(u,f):return u/u.sum() if u.sum()>0 else f
for i,q in enumerate(Q):
 w=W[i];d=W[t.as_tensor((y==y[i])&(np.arange(len(y))!=i),device='cuda')];assert len(d)==39
 A=(d[:,:,None]==w[None,None,:]).any(1).float();c=A.sum(0);f=prob(c,t.ones_like(c)/32)
 def co(a):return prob((a.sum(1)-1)@a,f)
 S=A.gather(0,t.rand_like(A).argsort(0));assert t.equal(S.sum(0),c)
 def balanced(a):
  m=a.sum(1);votes=a/m.clamp_min(1)[:,None];keep=(m>=2).float()
  pairs=a*(m-1)[:,None]/(m*(m-1)).clamp_min(1)[:,None]
  assert t.allclose(pairs,votes*keep[:,None],atol=1e-6)
  return prob(votes.sum(0),f),prob(pairs.sum(0),f),prob(keep@a,f)
 U=t.stack([f,co(A),co(S),*balanced(A),*balanced(S)]);assert (U.sum(1)-1).abs().max()<2e-6
 L=B[:,w];raw=t.cat([t.stack([B@post(q[0]),L[:,c.argmax()]]),U@L.T]).cpu();val=evaluate(raw,int(y[i]));rows.append(val.numpy())
 if i in (0,len(y)-1):
  ref=metrics.evaluate_batch([(x,int(y[i])) for x in raw],labs,200 if k else 0,200 if k else 100);checks.append(abs(ref[:,0]-val[0]).max().item());assert max(checks)<2e-5
 if i%250==0:print(i,flush=True)
np.savez_compressed('p707.npz',v=rows,y=y,idx=idx,checks=checks);print('done')
