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
photo=post(P[:N,0])
Q=load('q');D=t.stack([photo@post(q[0]) for q in Q]);assert (D>0).all()

K=((D+1)*.5).cpu();order=K.topk(cut).indices;ranks=t.full((len(y),N),N+1,dtype=t.long);ranks.scatter_(1,order,t.arange(1,cut+1).expand(len(y),cut))
m=photo.max(1).values;results=[];aps=[];errors=[]
for i,q in enumerate(Q):
 s=D[i].double().log();p=t.where(labs==int(y[i]))[0].cuda();n=t.where(labs!=int(y[i]))[0].cuda();z,ix=s[n].sort();u=s[p];j=t.searchsorted(z,u).clamp(1,len(n)-1);lo,hi=z[j-1],z[j];ok=(lo<u)&(u<hi)
 ids=t.cat([p,n[ix[j-1]],n[ix[j]]]);a=post(q[0]);c=photo[ids];w=(c*a).argmax(1);b=c.gather(1,w[:,None]).flatten();A=(a.max()/a[w]).double().log();B=(m[ids]/b).double().log()
 f=t.stack([s[ids],abs(A-B),A,B,t.maximum(A,B),a[w]*b/D[i,ids],(A==0)&(B>0),(B==0)&(A>0),(B==0)&(A==0),(B>0)&(A>0)],1).reshape(3,-1,10)
 t0=((u-lo)/(hi-lo).clamp_min(1.e-14)).clamp(0,1);neg=t.lerp(f[1],f[2],t0[:,None]);errors.append(abs(f[0,:,0]-neg[:,0])[ok].max().item() if ok.any() else 0)
 r=ranks[i,p.cpu()];pr=r.sort().values;v=(t.arange(1,len(p)+1)/pr);loss=t.empty_like(v);loss[r.argsort()]=1-v;loss=(loss*(r<=cut)/(r<=cut).sum().clamp_min(1)).cuda();aps.append(v[pr<=cut].mean().nan_to_num().item())
 same=(w.view(3,-1)==w[:len(p)]).all(0);row=[]
 for eps in (1.01,1.05):
  match=ok&(t.maximum(u-lo,hi-u)<=np.log(eps))
  for keep in [match,match&same]:
   for weights in [t.ones_like(loss),loss]:
    wt=weights.double()*keep;row.append(t.cat([t.stack([weights.double().sum(),wt.sum()]),wt@f[0],wt@neg]))
 results.append(t.stack(row).cpu().numpy())
np.savez_compressed('d647v.npz',v=results,y=y,idx=idx,ap=aps,err=errors);print('done')
