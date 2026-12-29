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
def stats(U,off=0):
 u=U[:,:,1].roll(off,1)-U[:,:,0];d=u;t32=U.topk(32).values[...,31:];d=d-(t32[:,:,1].roll(off,1)-t32[:,:,0]);std=d.square().mean((0,1)).sqrt().clamp_min(1e-6);return t.stack([(u*d).mean((0,1))/std,std])
def complete(q,st):
 m=q-q.topk(32).values[-1];a,b=st;return q+(m<0)*a*(-.5*(m/b)**2).exp()/2.506628274631
r=load('ref')[:,1].reshape(83,16,2,512);U=(90*(r@T.T)).log_softmax(-1);A=stats(U);B=stats(U,1);M=A.mean(-1,keepdim=True);S=A[:,t.randperm(T.shape[0])];del R,r,G
def cond(u,offset):
 y=u.roll(offset,1).flip(2);m=u-u.topk(32).values[...,31:];v=y-y.topk(32).values[...,31:];d=y-u
 avg=lambda x:x.mean((0,1,2));M,V,D=map(avg,(m,v,d));m=m-M;v=v-V;d=d-D;vr=avg(m*m).clamp_min(1e-7);r=avg(m*v)/vr;l=avg(m*d)/vr;v=v-r*m;sd=avg(v*v).clamp_min(1e-7).sqrt();return M,V,D,r,l,sd,avg(d*v)/sd

C=cond(U,0);E=cond(U,1);ix=t.randperm(len(T));F=tuple(x[ix]for x in C);del U
def pred(u,params):
 M,V,D,r,l,sd,c=params;m=u-u.topk(32).values[-1];x=(V+r*(m-M))/sd;p=.5*t.erfc(-x/2**.5);e=p*(D+l*(m-M))+c*(-.5*x*x).exp()/2.506628274631
 return (u+(m<0)*e).softmax(-1)
def score(q):
 u=(90*(q[1]@T.T)).log_softmax(-1);return t.stack([photo@post(q[0]),photo@post(q[1]),photo@pred(u,C),photo@pred(u,E),photo@complete(u,A).softmax(-1),photo@pred(u,F)])
scores,checks=run(score)
np.savez_compressed('p823.npz',scores=scores,y=y,idx=idx,checks=checks,refsha=cache['ref'][0],statsha=hashlib.sha256(t.stack(C).cpu().numpy().tobytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
