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

choices=[[10, 7], [0, 13], [11, 13], [14, 14], [14, 4], [12, 4], [13, 13], [0, 4], [0, 0], [5, 14], [13, 13], [14, 14], [14, 13], [13, 13], [6, 4], [11, 14], [2, 5], [7, 7], [0, 1]]
freeze='cde4d7044d8e5f4f1dcde18dc4e7a4abaa8066c5adc010f63059e25aebb214e2'
f=np.load('fresh.npz');assert str(f['h'])==hashfile(Path('q720.bin')) and f['overlap']==0 and not set(f['idx'])&set(idx)
q2=t.from_numpy(np.memmap('q720.bin',mode='c',dtype='<f4').reshape(-1,4,512)).cuda();assert len(q2)==len(f['idx'])
def make(c):
 out=U.clone()
 for j,l in enumerate(c):
  if l:
   for side in (0,1):
    if (l-1)%3 in (side,2):out[side,I[j]]=X[j,side,(l+2)//3]
 return out
banks=[U,V];names=['short','old601'];specs=[('own',[c[0]for c in choices]),('global',[c[1]for c in choices])]
for name,s in specs+[(m,[j*3]*19)for j,m in enumerate(['old','part','spatial','last','group'],1)]:banks.append(make(s));names.append(name)
for name,s in specs+[('old',[3]*19)]:
 for h,v in enumerate(s):banks.append(make([v if i==h else 0 for i in range(19)]));names.append(name+str(h))
R=t.stack(banks);assert R.shape==(66,2,601,512)
H=t.stack([(90*(P[:,0]@r[1].T)).softmax(-1)for r in R]);assert H.isfinite().all();L2=labs.cuda();rank=t.arange(1,cut+1,device='cuda');checks=[];t0=time.time()
print('locked',freeze,flush=True)
def test(qs,labels,nb):
 aps=[];hits=[];qids=[]
 for j,q in enumerate(qs[:,1]):
  a=(90*(R[:nb,0]@q)).softmax(-1);s=t.bmm(H[:nb],a.unsqueeze(-1)).squeeze(-1)
  qids.append(a.argmax(-1))
  top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices
  hit=(L2[top]==int(labels[j])).float();ap=(hit*hit.cumsum(1)/rank).sum(1)/hit.sum(1).clamp_min(1)
  aps.append(ap);hits.append(hit[:,:200].sum(1))
  if j in (0,len(qs)-1):
   z=metrics.evaluate_batch([(row,int(labels[j]))for row in s.cpu()],labs,200 if k else 0,200);checks.append(float(abs(z[:,0]-ap.cpu()).max()));assert abs(200*z[:,1]-hits[-1].cpu()).max()<.01
  if j%500==0:print(nb,j,round(time.time()-t0,2),flush=True)
 return [t.stack(x).cpu().numpy() for x in [aps,hits,qids]]
a,b,c=test(Q,y,9);d,e,g=test(q2,f['y'],len(R));assert np.isfinite(d).all() and max(checks)<.002
# Score evaluation is complete. Summarize per-source outputs for posthoc analyses, including retrieval counts.
ph=H.argmax(-1).cpu().numpy();lab=L['p'];ncls=len(f['classes']);ids=np.arange(601);photo_top1=np.stack([np.stack([np.bincount(row[lab==j],minlength=601)for row in ph])for j in range(ncls)]).astype('u2')
np.savez_compressed('p721.npz',pilot=a,idx=f['idx'],y=f['y'],q=g.astype('u2'),p=photo_top1,ap=d,hits=e.astype('u1'),names=names,checks=checks,freeze=freeze,bank=hashfile(root/'ids720.npz'),qhash=str(f['h']),model=hashfile(ck));print('done')
