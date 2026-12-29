import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,1].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
def run(fn):
 Q=load('q');assert len(Q)==len(y);values=[];checks=[]
 for i,q in enumerate(Q):
  scores=fn(q).cpu();val=evaluate(scores,int(y[i]));values.append(val.numpy())
  if i in (0,len(y)-1):
   actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
   checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<.00002
 return np.array(values),checks
photo=post(P[:N,0])
def moments(pair,shift):
 a,b=pair.unbind(2);b=b.roll(shift,1);v=t.stack([a,b],2).reshape(-1,32875);m=t.minimum(a,b).reshape(-1,32875);r=(v.view(-1,2,32875)-m[:,None]).flatten(0,1);h=r.sum(1,keepdim=True);d=v.sum(0);same=2*m.sum(0);u=r.view(-1,2,32875).flip(1).flatten(0,1);assert (same+r.sum(0)-d).abs().max()<1e-4
 return d,same,r,u/u.sum(1,keepdim=True).clamp_min(1e-20),r.sum(0)/h.sum()
def move(q,stat,off=False):
 d,s,r,w,g=stat;x=q/d
 return x*s+(((x@r.T).sum(-1,keepdim=True)*g) if off else (x@r.T)@w)
def variants(q,real,fake):return [move(q,real),move(q,real,True),move(q,fake)]
V=post(R.reshape(-1,512)).view(83,16,2,-1);extra=[]
for a in range(2):
 ref=V[a::2];test=V[1-a::2];q=test.flatten(0,2);b=test.flip(2).flatten(0,2);j=b.topk(32).indices;keep=~(j[:,:,None]==q.topk(32).indices[:,None,:]).any(2)
 extra.append(t.stack([(v.gather(1,j)*keep).sum(1).view(-1,32).mean(1) for v in [q,*variants(q,moments(ref,0),moments(ref,1))]],1).cpu().numpy())
real=moments(V,0);fake=moments(V,1);aux=[]
def score(q):
 h=post(q[1]);v=t.stack(variants(h,real,fake));aux.append(t.stack([v.sum(1),v.min(1).values,.5*(v-h).abs().sum(1)]));return t.stack([post(q[0])@photo.T,h@photo.T,P[:N,2]@q[2],P[:N,3]@q[3],*[u@photo.T for u in v]])
scores,checks=run(score)
np.savez_compressed('p845.npz',scores=scores,y=y,idx=idx,checks=checks,ref=np.concatenate(extra),aux=t.stack(aux).cpu().numpy(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
