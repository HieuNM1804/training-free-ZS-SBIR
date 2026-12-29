import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True)
def stats(U,off=0):
 u=U[:,:,1].roll(off,1)-U[:,:,0];d=u;t32=U.topk(32).values[...,31:];d=d-(t32[:,:,1].roll(off,1)-t32[:,:,0]);std=d.square().mean((0,1)).sqrt().clamp_min(1e-6);return t.stack([(u*d).mean((0,1))/std,std])
def complete(q,st):
 m=q-q.topk(32).values[-1];a,b=st;return q+(m<0)*a*(-.5*(m/b)**2).exp()/2.506628274631
r=load('ref')[:,1].reshape(83,16,2,512);U=(90*(r@T.T)).log_softmax(-1)
bins=t.tensor([.25,.5,1.,2.,3.,4.],device='cuda');out=[]

def cond(u,offset):
 y=u.roll(offset,1).flip(2);m=u-u.topk(32).values[...,31:];v=y-y.topk(32).values[...,31:];d=y-u
 avg=lambda x:x.mean((0,1,2));M,V,D=map(avg,(m,v,d));m=m-M;v=v-V;d=d-D;vr=avg(m*m).clamp_min(1e-7);r=avg(m*v)/vr;l=avg(m*d)/vr;v=v-r*m;sd=avg(v*v).clamp_min(1e-7).sqrt();return M,V,D,r,l,sd,avg(d*v)/sd
for side in [0,1]:
 train=U[1-side::2];a,b=stats(train);par=[cond(train,o)for o in (0,1)]
 for j,u in enumerate(U[side::2]):
  y=u.flip(1);base=u.topk(32);to=base.indices.flip(1);m=u-base.values[...,31:];z=-m/b;bucket=t.bucketize(z,bins);obs=(y>=base.values.flip(1)[...,31:]).float();sel=m<0
  terms=[(.5*t.erfc(z/2**.5),a*(-.5*z*z).exp()/2.506628274631)]
  for M,V,D,r,l,sd,c in par:
   x=(V+r*(m-M))/sd;p=.5*t.erfc(-x/2**.5);terms.append((p,p*(D+l*(m-M))+c*(-.5*x*x).exp()/2.506628274631))
  def hits(v):return int((v.unsqueeze(-1)==to.unsqueeze(-2)).any(-1).sum())
  for h,(p,e) in enumerate(terms):
   R=t.zeros(7,5,dtype=t.float64,device='cuda');X=t.stack([t.ones_like(u),obs,p,(y-u)*obs,e],-1);R.index_add_(0,bucket[sel],X[sel].double());new=(u+sel*e).topk(32).indices
   out.append([side+2*j,h,hits(base.indices),hits(new),*R.cpu().flatten().tolist()])
np.savez_compressed('p822.npz',results=out,refsha=cache['ref'][0],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
