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
from experiments.one_sketch.visual import Transformer,LayerNorm
from torch.nn.functional import normalize
def bank601():
 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashfile(ck)==CHECKPOINT_SHA;w=t.jit.load(str(ck),map_location='cpu').state_dict()
 n=24;mask=t.full((n,n),float('-inf')).triu_(1)
 enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
 ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
 tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
 def embed(x):
  e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)


 IDBITS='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'
 ids=np.frombuffer(zlib.decompress(base64.b64decode(IDBITS)),dtype='<u2').reshape(601,19)
 x=t.zeros((601,24),dtype=t.long,device='cuda');x[:,:5]=t.tensor([49406,320,3610,539,320]);x[:,5:]=t.from_numpy(ids.astype('i8'))
 return t.cat([embed(y)for y in x.split(128)])
B=bank601()
def qpost(x,T):return (90*(x@T.T)).softmax(-1)

a=np.load('p871.npz');assert np.array_equal(a['idx'],idx) and np.array_equal(a['y'],y);f=Path('features871.bin');assert hashlib.sha256(f.read_bytes()).hexdigest()==str(a['sha'])
V=t.from_numpy(np.memmap(f,mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072].copy()).reshape(-1,6,512).cuda();P=V[:N];Q=V[N:];vals=[];checks=[]

ref=np.load('p872.npz');assert str(a['sha'])==str(ref['cache']);C=len(np.unique(y));assert (np.bincount(y)==40).all();mats=[];scores=[];tie=[];errs=[];paths=[]
for bank,b in enumerate((None,B,T)):
 for j in (0,3,5):
  if b is not None:
   A=t.empty(N,len(b),device='cuda')
   for i in range(0,N,32):A[i:i+32]=qpost(P[i:i+32,j].contiguous(),b)
  else:A=P[:,j].contiguous()
  counts=t.zeros((2,6,C,N),dtype=t.int16);vals=[];ties=[]
  for i,q in enumerate(Q):
   U=qpost(q,b) if b is not None else q
   z=(U@A.T).cpu();target=int(y[i]);v=evaluate(z,target);vals.append(v.numpy())
   if i in [0,len(y)-1]:
    kd=metrics.evaluate_batch([(row,target) for row in z],labs,200 if k else 0,200 if k else 100);checks.append(float(abs(kd[:,0]-v[0].numpy()).max()));assert checks[-1]<2e-5
   zz=((z+1)*.5).clamp(t.finfo(t.float32).eps,1.)
   top=zz.topk(cut).indices[:,:200];wrong=labs[top]!=target
   val,ix=zz.masked_fill(labs==target,-2).topk(201);ties.append((val[:,199]==val[:,200]).numpy())
   counts[0,:,target].scatter_add_(1,ix[:,:200],t.ones_like(top,dtype=t.int16));counts[1,:,target].scatter_add_(1,top,wrong.short())
  v=np.stack(vals);scores.append(v);tie.append(np.stack(ties));assert (counts[0].sum(-1)==8000).all()
  assert np.max(abs(counts[1].sum((1,2)).numpy()/200/len(y)+v[:,1,:].astype(float).mean(0)-1))<1e-6
  if bank:
   e=np.max(abs(v[:,0,:]-ref['scores'][:,6*(bank-1)+j,0,:]));errs.append(float(e));assert e<.00002,e
  M=counts.double()/40;mats.append((M@M.transpose(-1,-2)).numpy());paths.append(M.sum(-1).numpy());print(bank,j,flush=True);del A
np.savez_compressed('p896.npz',cross=mats,totals=paths,ap=np.array(scores)[:,:,0,:],ties=tie,errs=errs,checks=checks,y=y,idx=idx,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cache=str(a['sha']));print('done')
