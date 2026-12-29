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
for side in [0,1]:
 a,b=stats(U[1-side::2]);ref=U[side::2]
 for j,(u,r) in enumerate(zip(ref,ref.roll(-1,1))):
  y=u.flip(1);h=r.flip(1);m=u-u.topk(32).values[...,31:];z=-m/b;bucket=t.bucketize(z,bins);obs=(y>=y.topk(32).values[...,31:]).float();other=(h>=h.topk(32).values[...,31:]).float();p=.5*t.erfc(z/2**.5);e=a*(-.5*z*z).exp()/2.506628274631
  X=t.stack([t.ones_like(u),obs,p,(y-u)*obs,e,other,(h-u)*other,y-u,m,y-y.topk(32).values[...,31:]-m],-1);sel=m<0
  R=t.zeros(7,10,dtype=t.float64,device='cuda');R.index_add_(0,bucket[sel],X[sel].double());out.append(R.cpu().numpy())
np.savez_compressed('p821.npz',results=np.stack(out),refsha=cache['ref'][0],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
