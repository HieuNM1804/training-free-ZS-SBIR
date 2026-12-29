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
from experiments.one_sketch.paths import IDBITS,IDSHA
from experiments.one_sketch.visual import Transformer,LayerNorm
from torch.nn.functional import normalize
import base64
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype("<i4");assert hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA and len(ids)==len(T)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert hashfile(ck)==cache['sha'];w=t.jit.load(str(ck),map_location='cpu').state_dict()
n=8;mask=t.full((n,n),float('-inf')).triu_(1)
enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
def embed(x):
 e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)
def text(v):return t.cat([embed(t.tensor([[49406,320,1125,539,518,int(i),269,49407]for i in chunk],device='cuda'))for chunk in np.array_split(v,257)])
V=text(ids);del enc,w,tok,pos,proj,ln
A=P[:N,0];H=post(A);J=(90*(A@V.T)).softmax(-1);details=[]
def score(q):
 u=post(q[1]);j=u.argmax();a=u[j];r=u.clone();r[j]=0;Z=[];ev=[];mut=[]
 for L,M in [(H,T),(J,V)]:
  xl=L[:,j].double();ll=1-xl;near=ll<1e-3
  if near.any():
   v=L[near].clone();v[:,j]=0;ll[near]=v.double().sum(1)
  b=(L@r).double()/ll;z=xl.log()-ll.log();Z.append((b,z));ev.append(L@u)
  assert (ev[-1]-b*ll-xl*a).abs().max()<1e-5
 def read(b,z):return (b+z.sigmoid()*(a-b)).float()
 (b,g),(c,h)=Z;D=(90*(A@(V[j]-T[j]))).double();d=h-g-D
 details.append([float(a),float(D.mean()),float(d.mean()),float(D.std()),float(d.std()),float((D+d).std())]);return t.stack([H@post(q[0]),ev[0],read(b,g+D),read(c,h-D),ev[1],read(b,h),read(c,g),read(b,g+d)])
scores,checks=run(score)
np.savez_compressed('p810.npz',scores=scores,y=y,idx=idx,checks=checks,details=details,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
