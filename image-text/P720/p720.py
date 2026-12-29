from pathlib import Path
import numpy as np, torch as t, sys, hashlib,json,time
from torch.nn.functional import normalize
from experiments.one_sketch.visual import Transformer,LayerNorm
from b1_717 import rebuild,query
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
D=np.load(root/'ids717.npz');tokens=t.from_numpy(D['ids'].astype('i8')).cuda();assert tokens.shape[:2]==(18,601)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert hashfile(ck)==cache['sha']==meta['model'];w=t.jit.load(str(ck),map_location='cpu').state_dict()
n=tokens.shape[-1];mask=t.full((n,n),float('-inf')).triu_(1)
enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
def embed(x):
 e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)
B={key:t.cat([embed(x)for x in ids.split(128)]) for key,ids in zip(D['keys'],tokens)}
assert all(v.isfinite().all()for v in B.values())
D2=np.load(root/'ids720.npz');ids=t.from_numpy(D2['ids'].astype('i8')).cuda();I=D2['index'];assert ids.shape==(19,2,6,n)
X=t.cat([embed(x)for x in ids.reshape(-1,n).split(128)]).view(19,2,6,512)
U=t.stack([B['0short'],B['6short']]);V=t.stack([B['0specific'],B['6specific']]);assert (X[:,:,0]-U[:,I].transpose(0,1)).abs().max()<1e-5 and (X[:,:,1]-V[:,I].transpose(0,1)).abs().max()<1e-5
del w,enc,ln,tok,pos,proj
print('encoded',len(B),hashfile(root/'ids717.npz'),flush=True)
def load(key):
 p=Path(key+'.bin');assert hashfile(p)==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)[:N]).cuda()
P=load('p');Q=load('q');T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
err=float((T@B['0short'][160]).max());assert err>.99999
print('dog dot',err,flush=True)
print('cache',N,len(Q),flush=True)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)==len(Q)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].sum(1)])

# One RGB query per evaluation. Single entry ablations. Compute changed softmaxes directly.
z=P[:,0];ph=(90*z@U[1].T).softmax(-1);changed=[];al=[];sel=[]
for i,col in enumerate(I):
 for j in range(1,6):
  b=U[1].clone();b[col]=X[i,1,j];changed.append((90*(z@b.T)).softmax(-1));al.append(i);sel.extend([0,len(changed),len(changed)])
ph=(90*(z@U[1].T)).softmax(-1);H=t.stack([ph,*changed]);del changed
cols=t.as_tensor(I[al],device='cuda');text=X[:,0,1:].flatten(0,1);a=t.arange(len(cols),device='cuda');labsGPU=labs.cuda();start=time.time();values=[];checks=[];G=t.arange(1,cut+1,device='cuda')
print('start',H.shape,flush=True)
for i,q in enumerate(Q[:,1]):
 v=90*(q@U[0].T);u=v.repeat(len(cols),1);u[a,cols]=90*(q@text.T);A=u.softmax(-1);orig=v.softmax(0);S0=ph@orig;S1=A@ph.T
 S23=t.bmm(t.stack([orig.expand_as(A),A],-2),H[1:].transpose(1,2));s=t.cat([S0[None],t.cat([S1[:,None],S23],1).flatten(0,1)])
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labsGPU[top]==int(y[i])).float();ap=(hit*hit.cumsum(1)/G).sum(1)/hit.sum(1).clamp_min(1);values.append(ap)
 if i in (0,len(Q)-1):
  check=s[::7].cpu();actual=metrics.evaluate_batch([(row,int(y[i])) for row in check],labs,200 if k else 0,200)
  checks.append(float(abs(actual[:,0]-ap[::7].cpu()).max()));print('check',checks,flush=True)
 if i%200==0:print(i,round(time.time()-start,1),flush=True)
A=t.stack(values).cpu().numpy();assert A.shape==(len(y),286) and np.isfinite(A).all()
np.savez_compressed('p720.npz',ap=np.stack([A[y==j].mean(0,dtype=np.float64) for j in np.unique(y)]),y=y,idx=idx,checks=checks,bank=hashfile(root/'ids720.npz'),model=cache['sha']);print('done')
