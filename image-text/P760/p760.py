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
assert hashfile(root/'ids717.npz')=='45ad30e12aaf64a31b0f76a27bc04286871f4df26144211d2958a4cd409987e0'
assert hashfile(root/'ids720.npz')=='021b134519175196b0741c749b6cb048fa9d549c10f8990f5b89499296a94089'
def ref(key):
 p=Path(key+'.bin');assert hashfile(p)==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)[N if key=='p' else 0:]).cuda()
P=ref('p')[:,0];Q=ref('ref')[:,1].reshape(83,16,2,512);assert len(P)==1328
# References were independently encoded from individual images in P630.
u=90*Q.double()@U[0].double().T
prod=u.sum(2).softmax(-1);single=u.softmax(-1).mean(2);null=t.zeros_like(prod)
for j in range(1,16):
 for h in [0,1]:null+=(u[:,:,h]+u[:,:,1-h].roll(j,1)).softmax(-1)/30
R=t.stack([prod,single,null]).reshape(3,1328,601);assert (R.sum(-1)-1).abs().max()<1e-9
def score(A):
 H=(90*P.double()@A.double().T).log_softmax(1).log_softmax(0);return (R*H).sum((1,2))/1328
s=score(U[1]);o=[]
for i,col in enumerate(I):
 for j in range(1,6):
  A=U[1].clone();A[col]=X[i,1,j];o.append((score(A)-s).cpu().numpy())
np.savez_compressed('p760.npz',D=o,I=I,base=s.cpu().numpy(),ref=cache['refsha'],code=hashfile(Path(__file__)));print('done')
