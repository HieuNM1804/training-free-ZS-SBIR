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
X=t.from_numpy(np.memmap(f,mode='c',dtype='<f4').reshape(N+len(y),-1)).cuda()
Z=T-T.mean(0);L=t.linalg.cholesky((Z.T@Z).double()).float();eye=t.eye(12,device='cuda');W=att.out_proj.weight.T.view(12,64,768)
def parts(q):
 g=q[:,3072:3084,None];u,m,c=q[:,3121:].split(768,1);m=m.view(-1,12,64);c=c.view(-1,12,64);base=(1-g)*m
 def after(z):
  r=u[:,None,:]+att.out_proj(z.flatten(2)+bv);return F.normalize(v.ln_post(r+b.mlp(b.ln_2(r)))@v.proj,dim=-1)
 z=after(t.cat([base[:,None],base[:,None]+eye[None,:,:,None]*(g*c)[:,None],base[:,None]+eye[None,:,:,None]*(g*m)[:,None]],1));dc,dm=(z[:,1:]-z[:,:1]).chunk(2,1)
 z0=q[:,:2048].reshape(-1,4,512)
 h=(g*c,g*m);o=[t.einsum('bhd,hdk->bhk',r,W)for r in h];l=[dc@L,dm@L]
 return [t.stack([F.normalize(x.flatten(1),dim=-1)for x in pair],1) for pair in [h,o,[x.sum(1)for x in o],l,[x.sum(1)for x in l],[(z0[:,j]-z0[:,1])@L for j in (0,3)]]]
R=[parts(q)for q in X.split(32)];vals=[];gaps=[];checks=[]
for n in range(6):
 z=t.cat([x[n]for x in R]);G=z[:N].flatten(0,1);Q=z[N:];ds=[]
 def score(q):
  s=(q@G.T).reshape(2,N,2).transpose(1,2).reshape(4,N);return s
 r,ch=run(score);vals.append(r);checks.extend(ch)
 for j,q in enumerate(Q):
  s=score(q).cpu();good=labs==int(y[j]);ds.append((s[:,good].mean(1)-s[:,~good].mean(1)).numpy())
 gaps.append(ds);print(n,flush=True)
np.savez_compressed('p876.npz',scores=np.stack(vals,1),gaps=np.stack(gaps,1),checks=checks,idx=idx,y=y,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cache=str(a['sha']));print('done')
