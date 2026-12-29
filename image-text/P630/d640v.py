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
def run(fn):
 Q=load('q');assert len(Q)==len(y);values=[];checks=[]
 for i,q in enumerate(Q):
  scores=fn(q).cpu();val=evaluate(scores,int(y[i]));values.append(val.numpy())
  if i in (0,len(y)-1):
   actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
   checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<.00002
 return np.array(values),checks

a=R.mean((0,1,2));b=G.mean((0,1));mid=.5*(a+b);u=t.nn.functional.normalize(b-a,dim=0);sham=t.nn.functional.normalize(t.randn_like(u),dim=0)
def proj(x,m,v):return x-((x-m)@v)[...,None]*v
Q=load('q');X=P[:N,0];assert len(Q)==len(y)
variants=[lambda x,m:x,lambda x,m:proj(x,mid,u),lambda x,m:x+mid-m,lambda x,m:proj(x,m,sham)+mid-m,lambda x,m:proj(x,m,u)]
vals=[];checks=[];raw=[]
for index,fn in enumerate(variants):
 photo=post(fn(X,b));meas=[];record=[]
 for i,q in enumerate(Q):
  score=photo@post(fn(q[0],a));row=score.cpu()[None];val=evaluate(row,int(y[i]));meas.append(val[:,0].numpy())
  if index<2:record.append(score)
  if i in (0,len(y)-1):
   actual=metrics.evaluate_batch([(row[0],int(y[i]))],labs,200 if k else 0,200 if k else 100)
   checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<2e-5
 if index<2:raw.append(t.stack(record))
 vals.append(meas);del photo,record;t.cuda.empty_cache();print('scored',index,'peak',t.cuda.max_memory_allocated())
scores=np.stack(vals,axis=-1);D,E=raw;assert (D>0).all() and (E>0).all()
Z=t.stack([D.log(),E.log()]);assert Z.isfinite().all()
S=((D+1)*.5).cpu();ap=[];res=[];J=t.stack([t.where(t.from_numpy(y)==j)[0] for j in range(int(labs.max())+1)]).cuda();assert J.shape[1]==40
top=S.topk(200).indices.cuda();short=t.zeros_like(D,dtype=t.bool).scatter_(1,top,True);K=S.cuda()
for h in [cut]:
 O=S.topk(h).indices;hit=(labs[O]==t.from_numpy(y)[:,None]);L=[]
 for i,(o,r) in enumerate(zip(O,hit)):
  ix=t.where(r)[0];bad=t.where(~r)[0];p=o[ix];b=o[bad];n=len(p)
  if not n:L.append([0.]*23);continue
  z=S[i,b];slots=t.searchsorted(-z,-S[i,p]);weight=slots.double()/((ix+1)*n);loss=weight.sum();ap0=(1+t.arange(n)).double()/(ix+1);a0=ap0.mean();assert loss<1-a0+1.e-6
  v=[float(a0),float(loss),1.];
  for seed in (42,2026):
   if loss==0:v.extend([0.]*10);continue
   gen=t.Generator().manual_seed(seed+10000*i);u=t.multinomial(weight,512,True,generator=gen);a=p[u].cuda();c=b[(t.rand(512,generator=gen)*slots[u]).long()].cuda();j=J[labs[c.cpu()].cuda()];d=D[i,c].double()/D[i,a];assert d.min()>1
   f=D[j,c[:,None]].double()/D[j,a[:,None]].double()
   first=(Z[:,i,a]-Z[:,i,c])[:,:,None];second=Z[:,j,c[:,None]]-Z[:,j,a[:,None]]
   reverse=(K[j,c[:,None]]<K[j,a[:,None]])
   for mask in (reverse,reverse & short[j,c[:,None]] & short[j,a[:,None]]):
    den=mask.sum(1).clamp_min(1);v.append(mask.any(1).double().mean().item())
    for ok in (first+second>0,(first>0)&(second>0)):
     v.extend((((mask[None]&ok).sum(2)/den[None]).double().mean(1)).tolist())
  L.append(v)
 res.append(L)
np.savez_compressed('d640v.npz',v=res,idx=idx,y=y,scores=scores,checks=checks,peak=t.cuda.max_memory_allocated());print('done')
