import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,5,512)).cuda()
P=load('p');T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

def jp(x,b):
 x=x.double().expand_as(b);b=b.double();o=(b/x).argsort(1);u=x.gather(1,o);v=b.gather(1,o)
 left=u.cumsum(1);right=v.flip(1).cumsum(1).flip(1)-v
 return (u*v/(left*v+right*u)).sum(1)
x,y0=[t.randn(7,32,device='cuda',dtype=t.float64).softmax(1) for _ in range(2)]
ref=t.maximum(x[:,None,:]/x[:,:,None],y0[:,None,:]/y0[:,:,None]).sum(2).reciprocal().sum(1)
assert t.allclose(jp(x,y0),ref,atol=1e-12,rtol=0) and t.allclose(jp(y0,x),ref,atol=1e-12,rtol=0)
photo=post(P[:N,0])
Q=load('q');D=t.stack([photo@post(q[0]) for q in Q]);assert (D>0).all()

K=((D+1)*.5).cpu();order=K.topk(cut).indices;ranks=t.full((len(y),N),N+1,dtype=t.long);ranks.scatter_(1,order,t.arange(1,cut+1).expand(len(y),cut))
m=photo.max(1).values;results=[];aps=[];errors=[]
for i,q in enumerate(Q):
 s=D[i].double().log();p=t.where(labs==int(y[i]))[0].cuda();n=t.where(labs!=int(y[i]))[0].cuda();z,ix=s[n].sort();u=s[p];j=t.searchsorted(z,u).clamp(1,len(n)-1);lo,hi=z[j-1],z[j];ok=(lo<u)&(u<hi)
 keep=ok&(t.maximum(u-lo,hi-u)<=np.log(1.05));ii=t.cat([p,n[ix[j-1]],n[ix[j]]]);sel=keep.repeat(3);q1=post(q[0]);f=t.zeros((len(ii),5),device='cuda',dtype=t.double);f[:,0]=s[ii];vals=[]
 for id0 in ii[sel].split(256):
  if not len(id0):continue
  b=photo[id0];J=jp(q1,b);H=t.minimum(q1,b).double().sum(1);C=t.nn.functional.cosine_similarity(q1[None],b)
  assert (J<=H+1e-5).all() and J.isfinite().all();vals.append(t.stack([J,H,C,J/H],1))
 if vals:f[sel,1:]=t.cat(vals)
 f=f.view(3,-1,5)
 t0=((u-lo)/(hi-lo).clamp_min(1.e-14)).clamp(0,1);neg=t.lerp(f[1],f[2],t0[:,None]);errors.append(abs(f[0,:,0]-neg[:,0])[ok].max().item() if ok.any() else 0)
 r=ranks[i,p.cpu()];pr=r.sort().values;v=(t.arange(1,len(p)+1)/pr);loss=t.empty_like(v);loss[r.argsort()]=1-v;loss=(loss*(r<=cut)/(r<=cut).sum().clamp_min(1)).cuda();aps.append(v[pr<=cut].mean().nan_to_num().item())
 row=[]
 for eps in (1.01,1.05):
  match=ok&(t.maximum(u-lo,hi-u)<=np.log(eps))
  for weights in (t.ones_like(loss),loss):
   wt=weights.double()*match;row.append(t.cat([t.stack([weights.double().sum(),wt.sum()]),wt@f[0],wt@neg]))
 results.append(t.stack(row).cpu().numpy())
 if i%100==0:print(i,flush=True)
np.savez_compressed('p673.npz',v=results,y=y,idx=idx,ap=aps,err=errors);print('done')
