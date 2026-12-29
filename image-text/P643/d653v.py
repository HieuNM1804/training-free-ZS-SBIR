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

Q=load('q');records=[];checks=[];pairs=[];base=[]
for j,qs in [(0,[0]),(3,[0])]:
 gallery=post(P[:N,j]);print('readout',j,flush=True)
 for h in qs:
  vals=[];pairs.append([h,j])
  for i,q in enumerate(Q):
   d=gallery@post(q[h]);assert d.isfinite().all();s=(d.cpu()+1)*.5;target=labs==int(y[i]);ids=s.topk(cut).indices;hit=target[ids].float();a=(hit*hit.cumsum(0)/t.arange(1,cut+1)).sum()/hit.sum().clamp_min(1)
   order=s.topk(N).indices;mask=target[order];rank=t.where(mask)[0]+1;cnt=len(rank);pr=t.arange(1,cnt+1).double()/rank
   start=rank<=200;hits=start.sum().item();u=pr[start].sum()/max(1,hits);tail=t.zeros(N,dtype=t.float64);tail[order[mask][~start]]=pr[~start]/cnt
   if j==0:base.append(tail)
   prior=base[i];stay=(tail>0)&(prior>0);change=tail-prior
   short=s.topk(200).indices;pre=order[:200];limit=s[pre[-1]]
   gained=short[~t.isin(short,pre)];lost=pre[~t.isin(pre,short)];assert len(gained)==len(lost) and (s[gained]==limit).all() and (s[lost]==limit).all()
   vals.append([pr.mean(),hits/cnt,u,tail.sum(),change[stay].sum(),tail[prior==0].sum(),-prior[tail==0].sum(),hits,cnt,target[short].sum().item(),len(gained),(s==limit).sum().item()])
  records.append(vals)
 del gallery;t.cuda.empty_cache()
np.savez_compressed('d653v.npz',v=np.asarray(records,dtype='f8').transpose(1,0,2),y=y,idx=idx);print('done')
