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
m=t.stack([cm(V[i],U[1-i])-cm(U[i],U[1-i]) for i in range(2)])
mask=m>0;perm=mask[:,rng.permutation(601)];assert (mask.sum(1)==perm.sum(1)).all()
banks=[U,V];names=['short','specific']
for h,key in [(mask,'text'),(perm,'rand')]:
 for i,s in enumerate(['sketch','photo','both']):
  g=h.clone()
  if i<2:g[1-i]=False
  banks.append(t.where(g[...,None],V,U));names.append(key+s)
print('fixed',m.shape,mask.sum(1),flush=True)
R=t.stack(banks);H=t.stack([(90*(P[:,0]@r[1].T)).softmax(-1) for r in R]);checks=[]
f=np.load('fresh.npz');assert str(f['h'])==hashfile(Path('q720.bin')) and f['overlap']==0 and not set(f['idx'])&set(idx)
q2=t.from_numpy(np.memmap('q720.bin',mode='c',dtype='<f4').reshape(-1,4,512)).cuda();labels=np.r_[y,f['y']];allq=t.cat([Q[:,1],q2[:,1]])
a=[];L2=labs.cuda();rank=t.arange(1,cut+1,device='cuda')
for j,q in enumerate(allq):
 w=(90*(R[:,0]@q)).softmax(-1);s=t.bmm(H,w.unsqueeze(-1)).squeeze(-1)
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices
 hit=(L2[top]==int(labels[j])).float();ap=(hit*hit.cumsum(1)/rank).sum(1)/hit.sum(1).clamp_min(1);a.append(ap)
 if j in (0,len(Q)-1,len(Q),len(labels)-1):
  e=metrics.evaluate_batch([(row,int(labels[j]))for row in s.cpu()],labs,200 if k else 0,200);checks.append(float(abs(e[:,0]-ap.cpu()).max()))
 if j%1000==0:print(j,flush=True)
# Only after retrieval. If a single name changes, the best rival is the former winner except for that winner itself. No gallery statistics in the predictor.
out={}
for name,X,Y,i in [('sketch',Q[:,1],y,0),('fresh',q2[:,1],f['y'],0),('photo',P[:,0],L['p'],1)]:
 z=X@U[i].T;b=X@V[i].T;mx,ii=z.topk(2,dim=1);rival=mx[:,:1].expand_as(z).clone();rival.scatter_(1,ii[:,:1],mx[:,1:2]);win=t.stack([z>rival,b>rival],2)
 cls=t.from_numpy(Y).cuda();out[name]=t.stack([win[cls==j].sum(0)for j in range(len(f['classes']))]).cpu().numpy().astype('i4');out[name+'n']=np.bincount(Y)
 assert (win[:,:,0].sum(1)<=1).all();print(name,'ties',int((win[:,:,0].sum(1)==0).sum()),flush=True)
assert max(checks)<.00005;A=t.stack(a).cpu().numpy();assert np.isfinite(A).all()
np.savez_compressed('p726.npz',**out,margin=m.cpu().numpy(),mask=mask.cpu().numpy(),permuted=perm.cpu().numpy(),names=names,ap=A,y=labels,idx=idx,extra=f['idx'],classes=f['classes'],checks=checks,model=hashfile(ck),bank=hashfile(root/'ids717.npz'));print('done')
