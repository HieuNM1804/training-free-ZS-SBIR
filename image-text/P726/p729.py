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
R=t.stack([U,t.stack([V[0],U[1]]),t.stack([U[0],V[1]]),V]);H=t.stack([(90*(P[:,0]@r[1].T)).softmax(-1)for r in R]);checks=[]
f=np.load('fresh.npz');assert str(f['h'])==hashfile(Path('q720.bin')) and f['overlap']==0 and not set(f['idx'])&set(idx)
q2=t.from_numpy(np.memmap('q720.bin',mode='c',dtype='<f4').reshape(-1,4,512)).cuda();labels=np.r_[y,f['y']];allq=t.cat([Q[:,1],q2[:,1]])
a=[];L2=labs.cuda();rank=t.arange(1,cut+1,device='cuda')
# Score first, assign per-photo AP loss after ranking. Preserve CPU KD sorting semantics including ties.
results=[];ranks=t.arange(1,cut+1,dtype=t.float64);E=t.arange(N);start=time.time()
for j,q in enumerate(allq):
 w=(90*(R[:,0]@q)).softmax(-1);s=t.bmm(H,w.unsqueeze(-1)).squeeze(-1).cpu();d=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.);top=d.topk(cut).indices
 pos=labs==int(labels[j]);hit=pos[top];count=hit.sum(1,keepdim=True);Z=count.clamp_min(1);ap=((hit*hit.cumsum(1))/ranks).sum(1)/Z[:,0]
 mass=(hit.double()/ranks/Z).flip(1).cumsum(1).flip(1)*(~hit);loss=t.zeros_like(d,dtype=t.float64).scatter_(1,top,mass);zero=(count[:,0]==0).double()
 assert (loss.sum(1)+zero+ap-1).abs().max()<1e-9
 # Keep official in-cut ties, then append highest out-of-cut negatives.
 neg=d.masked_fill(pos[None],-1.);neg.scatter_(1,top,neg.gather(1,top)+2*(~hit));ix=neg.topk(200).indices;hard=t.zeros_like(d,dtype=t.bool).scatter_(1,ix,True);assert not pos[ix].any()
 group=2*hard[0].long()+hard[3].long();diff=loss[3]-loss[0];terms=t.zeros(4,dtype=t.float64).scatter_add_(0,group,diff)
 vals=t.cat([ap,terms,(zero[3]-zero[0]).view(1),(group==1).sum().view(1).double(),hit[:,:200].sum(1).double()]);results.append(vals.numpy())
 if j in (0,len(Q)-1,len(Q),len(labels)-1):
  e=metrics.evaluate_batch([(row,int(labels[j]))for row in s],labs,200 if k else 0,200);checks.append(float(abs(e[:,0]-ap).max()))
 if j%800==0:print(j,round(time.time()-start,2),flush=True)
out=np.array(results);assert max(checks)<.00005 and np.isfinite(out).all();np.savez_compressed('p729.npz',v=out.astype('f4'),y=labels,idx=idx,extra=f['idx'],classes=f['classes'],checks=checks,model=hashfile(ck),bank=hashfile(root/'ids717.npz'));print('done')
