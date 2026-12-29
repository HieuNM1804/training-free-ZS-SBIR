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

U=t.stack([B['0short'],B['6short']]);V=t.stack([B['0specific'],B['6specific']]);rng=np.random.default_rng(42)
def cm(a,b):
 r=a.double()@b.double().T;return r.diag()-r.fill_diagonal_(-t.inf).amax(1)
def reference(key):
 p=Path(key+'.bin');assert hashfile(p)==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
refs=[reference('ref')[:,1],reference('p')[N:,0]];assert list(map(len,refs))==[2656,1328]
mu=t.stack([x.double().mean(0) for x in refs]);bias=((V-U).double()*mu[:,None]).sum(-1).float();perm=bias[:,rng.permutation(601)]
zero=t.zeros_like(bias);banks=[U,V,V,V];names=['short','specific','D','shuffle'];cor=[zero,zero,bias,perm]
for i in range(2):
 b=U.clone();b[i]=V[i];off=zero.clone();off[i]=bias[i];banks.extend([b,b]);cor.extend([zero,off]);names.extend([['sketch','photo'][i]+a for a in ['_raw','_D']])

Y=P[:,0].double();l0=Y@U[1].double().T;l1=Y@V[1].double().T
readouts=[l0,l1,(90*l0).log_softmax(1),(90*l1).log_softmax(1),(90*(l1-bias[1].double())).log_softmax(1)]
# All predictor outputs precede the label-dependent audit. Store per-class, per-term diagnostics only.
fields=['auc','tail','fixed_raw','fixed_post','AP','hits'];out=[]
for j in range(len(np.unique(L['p']))):
 mask=t.from_numpy(L['p']==j).cuda();hard=[x[~mask].topk(200,dim=0).indices for x in [l0,readouts[2]]];rs=[]
 for x in readouts:
  pos=x[mask].T.contiguous();neg=x[~mask].T.contiguous()
  def auc(n):
   n=n.sort(1).values.contiguous();return (t.searchsorted(n,pos)+t.searchsorted(n,pos,right=True)).double().mean(1)/(2*n.size(1))
  hit=mask[x.argsort(dim=0,descending=True)].double();ap=(hit*hit.cumsum(0)/t.arange(1,N+1,device='cuda')[:,None]).sum(0)/mask.sum()
  rs.append(t.stack([auc(neg),auc(neg.topk(200).values),*[auc(neg.gather(1,h.T))for h in hard],ap,hit[:200].sum(0)],1))
 out.append(t.stack(rs).cpu().numpy());
 if j%5==0:print(j,flush=True)
f=np.load('fresh.npz');out=np.stack(out);assert np.isfinite(out).all()
np.savez_compressed('p728.npz',v=out.astype('f4'),classes=f['classes'],fields=fields,names=['cos0','cos1','post0','post1','D'],bank=hashfile(root/'ids717.npz'),model=hashfile(ck),N=N);print('done')
