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
def context(u,B):
 p=u.exp();d=(B*B).sum(1);return ((p@B)@B.T-p*d)/(1-p).clamp_min(1e-7)
def margin(u):return u-u.topk(32).values[...,-1:]
def moments(U,C,off):
 Y=U.roll(off,1).flip(2);m=margin(U);z=margin(Y);d=Y-U
 avg=lambda t0:t0.mean((0,1,2));M,F,Z,D=map(avg,(m,C,z,d));m=m-M;f=C-F;z=z-Z;d=d-D
 proj=lambda x,q:avg(x*q)/avg(q*q).clamp_min(1e-15)
 h=proj(f,m);f=f-h*m;r=proj(z,m);s=proj(z,f);a=proj(d,m);b=proj(d,f);e=z-r*m-s*f;sd=avg(e*e).sqrt().clamp_min(1e-6);cross=avg(e*d)/sd
 return M,F,Z,D,h,r,s,a,b,sd,cross
def impute(u,c,g):
 M,F,Z,D,h,r,s,a,b,sd,cross=g;m=margin(u);x=m-M;v=c-F-h*x;t0=(Z+r*x+s*v)/sd;prob=.5*t.erfc(-t0/2**.5);mu=prob*(D+a*x+b*v)+cross*(-.5*t0*t0).exp()/2.506628274631
 return (u+(m<0)*mu).softmax(-1),prob

r=load('ref')[:,1].reshape(83,16,2,512);U=(90*(r@T.T)).log_softmax(-1);B=T-T.mean(0);W=B[t.randperm(len(T))]
C=context(U,B);H=context(U,W)
def make(train):
 u=U[train];a=C[train];return [moments(u,a,0),moments(u,t.zeros_like(a),0),moments(u,a,1),moments(u,H[train],0)]
ref=[]
for side in [0,1]:
 params=make(slice(1-side,None,2))
 for j in range(side,83,2):
  u=U[j];ix=u.topk(32).indices;goal=ix.flip(1);g=t.zeros_like(u,dtype=t.bool).scatter_(-1,goal,True);sel=margin(u)<0
  hits=lambda i:int(g.gather(-1,i).sum())
  for h,(c,a) in enumerate(zip([C[j],t.zeros_like(C[j]),C[j],H[j]],params)):
   new,p=impute(u,c,a);best=p.masked_fill(~sel,-1).topk(32).indices
   ref.append([j,h,hits(ix),hits(new.topk(32).indices),hits(best),int((sel&g).sum()),float((p[sel]-g[sel].float()).square().sum())])
params=make(slice(None));del r,U,C,H,R,G
aux=[]
def score(q):
 u=(90*(q[1]@T.T)).log_softmax(-1);c=context(u,B);v=[impute(u,x,a)[0]for x,a in zip([c,t.zeros_like(c),c,context(u,W)],params)]
 aux.append([int((~t.isin(z.topk(32).indices,u.topk(32).indices)).sum())for z in v]);return t.stack([photo@post(q[0]),photo@post(q[1]),*[photo@z for z in v]])
scores,checks=run(score)
np.savez_compressed('p832.npz',scores=scores,checks=checks,y=y,idx=idx,ref=ref,aux=aux,statsha=hashlib.sha256(t.stack(params[0]).cpu().numpy().tobytes()).hexdigest(),refsha=cache['ref'][0],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
