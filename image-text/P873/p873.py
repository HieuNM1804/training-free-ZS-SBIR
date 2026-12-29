import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
def run(fn):
 assert len(Q)==len(y);values=[];checks=[]
 for i,q in enumerate(Q):
  scores=fn(q).cpu();val=evaluate(scores,int(y[i]));values.append(val.numpy())
  if i in (0,len(y)-1):
   actual=metrics.evaluate_batch([(row,int(y[i])) for row in scores],labs,200 if k else 0,200 if k else 100)
   checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<.00002
 return np.array(values),checks
import base64,zlib
from experiments.one_sketch.worker import CHECKPOINT_SHA
a=np.load('p871.npz');assert np.array_equal(a['idx'],idx) and np.array_equal(a['y'],y);f=Path('features871.bin');assert hashlib.sha256(f.read_bytes()).hexdigest()==str(a['sha'])
from experiments.one_sketch.worker import VisionTransformer
from torch.nn import functional as F
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
w=t.jit.load(str(ck),map_location='cpu').state_dict();v=VisionTransformer(224,32,768,12,12,512);v.load_state_dict({z[7:]:x for z,x in w.items() if z.startswith('visual.')});v=v.float().eval().cuda().requires_grad_(False);del w
b=v.transformer.resblocks[11];att=b.attn;bv=att.in_proj_bias.chunk(3)[2]
X=t.from_numpy(np.memmap(f,mode='c',dtype='<f4').reshape(N+len(y),-1)).cuda();P=X[:N,2560:3072];Q=X[N:];A=post(P.contiguous())
Z=T-T.mean(0);H=Z.T@Z;eye=t.eye(12,device='cuda');params=[];errs=[]
def score(q):
 g=q[3072:3084];u,m,c=q[3121:].split(768);m=m.view(12,64);c=c.view(12,64);base=(1-g[:,None])*m
 def runlast(z):
  r=u+att.out_proj(z.reshape(-1,768)+bv);return F.normalize(v.ln_post(r+b.mlp(b.ln_2(r)))@v.proj,dim=-1)
 z=runlast(t.cat([base[None],base+(eye*g)[...,None]*c,base+(eye*g)[...,None]*m]));a,b0=(z[1:]-z[0]).chunk(2)
 def project(x):return ((x*a).sum(1)/(x*b0).sum(1).clamp_min(1e-20)).clamp(0,1)
 r=project(b0@H);e=project(b0);avg=(r*g).sum()/g.sum();params.append(t.stack([g,r,e]))
 if len(params)<=2:
  z0=a@Z.T;z1=b0@Z.T;alt=((z0*z1).sum(1)/z1.square().sum(1)).clamp(0,1);errs.append(float(abs(alt-r).max()));assert max(errs)<1e-4
 l=t.stack([r,r.roll(1),avg.expand_as(r),e]);new=runlast(base+(l*g)[...,None]*m);enc=t.cat([q[:3072].reshape(6,512)[[5,3,1]],new]);return post(enc)@A.T
scores,checks=run(score)
np.savez_compressed('p873.npz',scores=scores,params=t.stack(params).cpu().numpy(),errs=errs,checks=checks,y=y,idx=idx,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
