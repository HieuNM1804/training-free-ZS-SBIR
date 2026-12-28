"""Label-aware diagnostics only. All raw states from P376 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads(Path('encoded.json').read_text());ref=json.loads((old/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','nq','qsha','beta']) and m['indices']==list(range(m['nq']))
e=np.load(old/'eval.npz');y=e['q'];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==ref['n'] and n==m['nq']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
matrix=np.fromfile('features.bin','<f4').reshape(n,4,512)
assert np.isfinite(matrix).all() and abs(np.linalg.norm(matrix,axis=2)-1).max()<1e-5
X=t.from_numpy(matrix).cuda()
import base64,torch.nn.functional as F
sys.path.insert(0,str(base.parent));from experiments.one_sketch.paths import IDBITS,IDSHA
from experiments.one_sketch.visual import Transformer,LayerNorm
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4');assert sha256(ids.tobytes()).hexdigest()==IDSHA
sd=t.jit.load(str(ck),map_location='cpu').state_dict();mask=t.full((8,8),float('-inf'),device='cuda').triu_(1)
enc=Transformer(512,12,8,mask);enc.load_state_dict({a[12:]:b for a,b in sd.items() if a.startswith('transformer.')});enc=enc.eval().cuda()
ln=LayerNorm(512);ln.load_state_dict({a[9:]:b for a,b in sd.items() if a.startswith('ln_final.')});ln=ln.cuda()
tok,pos,proj=[sd[a].float().cuda() for a in ('token_embedding.weight','positional_embedding','text_projection')];del sd
seq=t.tensor([[49406,320,3610,539,320,int(i),269,49407]for i in ids],device='cuda');perm=t.randperm(len(ids),generator=t.Generator().manual_seed(42)).cuda()
enc.requires_grad_(False);ln.requires_grad_(False)
store=t.empty((len(ids),12,512),device='cuda')
def text(ii,role):
 z=tok[seq[ii]]+pos[:8];bs=len(ii)
 for j,b in enumerate(enc.resblocks):
  if role=='base':store[ii,j]=z[:,6]
  if role=='shuffled':z[:,6]=store[perm[ii],j]
  if role=='mean':z[:,6]=avg[j]
  a=b.attn;q,l,v=F.linear(b.ln_1(z),a.in_proj_weight,a.in_proj_bias).view(bs,8,3,8,64).permute(2,0,3,1,4)
  logit=(q/8)@l.transpose(-1,-2)+mask
  if role in ('direct','blocked'):logit[:,:,6,5]=-t.inf
  if role in ('relay','blocked'):logit[:,:,7,5]=-t.inf
  alpha=logit.softmax(-1)
  z=z+a.out_proj((alpha@v).transpose(1,2).reshape(bs,8,512));z=z+b.mlp(b.ln_2(z))
 return F.normalize(ln(z)[:,7]@proj,dim=-1)
roles=['base','relay'];banks=[T];chunks=t.arange(len(T),device='cuda').split(512)
checks=[]
for role in roles:
 h=t.cat([text(ii,role)for ii in chunks]);dev=(h-h[:1]).abs().max().item();checks.append([dev,(h-T).abs().max().item(),(h*T).sum(-1).mean().item()]);print(role,checks[-1],flush=True)
 if role=='base':
  avg=store.mean(0);assert (h-T).abs().max()<.0002
 if role=='blocked':assert dev<2e-4
 banks.append(h)
def infer(x):
 assert x.shape==(1,512)
 return (90*t.stack([(x.expand(4,-1).contiguous()@b.T)[0] for b in banks])).softmax(1)

# Inference uses only the sketch and the independent frozen dictionary.
rows=[];beg=time.time()
for i,x in enumerate(X):
 mat=infer(x[:1]);ix=mat.topk(32,1).indices
 # Post hoc measurements only. Candidate words never guide extraction.
 ixw=t.tensor(e['w'].astype('int64'),device=mat.device);valid=ixw>=0
 rank=t.stack([1+(mat>mat[:,j:j+1]).sum(1) if j>=0 else t.zeros(len(mat),device=mat.device,dtype=t.long) for j in e['w']],1)
 rows.append(rank.cpu().numpy().astype(np.uint16))
 if i%500==0:print(i,time.time()-beg,flush=True)
np.savez_compressed('p399.npz',r=np.stack(rows),y=y,w=e['w'],checks=checks,gridsha=sha256(matrix.tobytes()).hexdigest());print('done',time.time()-beg,flush=True)
