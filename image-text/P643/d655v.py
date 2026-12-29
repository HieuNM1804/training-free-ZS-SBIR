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
Q=load('q');A=post(P[:N,0]);B=post(P[:N,3]);scale=B.norm(dim=1)/A.norm(dim=1);result=[];checks=[]
assert Q.shape==(len(y),4,512) and len(A)==N and len(B)==N
errors=[];audit=[]
def calibrate(X,target):
 out=t.empty_like(target)
 for j in range(0,N,256):
  sl=slice(j,j+256);raw=90*(X[sl]@T.T);goal=target[sl].double().norm(dim=1,keepdim=True)
  old=raw.topk(2).values;gap=old[:,0]-old[:,1];limited=((raw*4096).softmax(1).norm(dim=1)<goal[:,0]-1e-5)
  logits=90*(X[sl].double()@T.double().T);logits-=logits.amax(1,keepdim=True)
  d=-logits.topk(2).values[:,1:2];assert (d>0).all()
  # exp(-40) bounds each nonleading term by 4.25e-18 at the upper bracket
  lo=t.zeros_like(goal);hi=40/d
  for _ in range(58):
   mid=(lo+hi)*.5;under=(logits*mid).softmax(1).norm(dim=1,keepdim=True)<goal
   lo=t.where(under,mid,lo);hi=t.where(under,hi,mid)
  out[sl]=(logits*((hi+lo)*.5)).softmax(1).float()
  audit.append(t.stack([gap.double(),d.flatten(),limited.double(),hi.flatten(),(out[sl].double().norm(dim=1)-goal.flatten()).abs()],1).cpu())
 err=(out.norm(dim=1)-target.norm(dim=1)).abs().max().item();print('calibration',err);assert err<1e-5;errors.append(err);return out
C=calibrate(P[:N,0],B);F=calibrate(P[:N,3],A)
for i,x in enumerate(Q):
 w=post(x[0]);d=A@w;f=B@w;scores=t.stack([d,C@w,F@w,f]).cpu();assert scores.min()>=0 and scores.max()<=1.00001
 out=[];terms=[];target=labs==int(y[i]);tail=[]
 for d0 in scores:
  s=(d0+1)*.5;o=s.topk(N).indices;rank=t.where(target[o])[0]+1;pr=t.arange(1,len(rank)+1).double()/rank
  u=t.zeros(N,dtype=t.float64);u[o[rank-1]]=pr/len(rank);terms.append(u);q=t.zeros(N,dtype=t.bool);q[o[200:]]=True;tail.append(q)
  r=target[s.topk(200).indices].double();a=(r*r.cumsum(0)/t.arange(1,201)).sum()/r.sum().clamp_min(1);out.append([pr.mean().item(),a.item(),r.sum().item()])
 both=tail[0]&tail[-1];v=t.stack(terms);result.append(np.column_stack([out,v[:,both].sum(1).numpy()]))
 if i in [0,len(y)-1]:
  for h,cut0 in enumerate([0,200]):
   gt=metrics.evaluate_batch([(d0,int(y[i]))for d0 in scores],labs,cut0,200);checks.append(abs(gt[:,0].cpu().numpy()-np.array(out)[:,h]).max())
assert max(checks)<2e-5
np.savez_compressed('d655v.npz',v=result,idx=idx,y=y,errors=errors,checks=checks,audit=t.cat(audit).view(2,N,5).numpy());print('done')
