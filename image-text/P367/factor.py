"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
import base64,torch.nn.functional as F
sys.path.insert(0,str(base.parent));from experiments.one_sketch.paths import IDBITS,IDSHA
from experiments.one_sketch.visual import Transformer,LayerNorm
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4');assert sha256(ids.tobytes()).hexdigest()==IDSHA
sd=t.jit.load(str(ck),map_location='cpu').state_dict();mask=t.full((8,8),float('-inf'),device='cuda').triu_(1)
enc=Transformer(512,12,8,mask);enc.load_state_dict({a[12:]:b for a,b in sd.items() if a.startswith('transformer.')});enc=enc.eval().cuda()
ln=LayerNorm(512);ln.load_state_dict({a[9:]:b for a,b in sd.items() if a.startswith('ln_final.')});ln=ln.cuda()
tok,pos,proj=[sd[a].float().cuda() for a in ('token_embedding.weight','positional_embedding','text_projection')];del sd
seq=t.tensor([[49406,320,3610,539,320,int(i),269,49407]for i in ids],device='cuda');perm=t.randperm(len(ids),generator=t.Generator().manual_seed(42)).cuda()
store=t.empty((len(ids),12,8,2,6),device='cuda')
def text(ii,role):
 z=tok[seq[ii]]+pos[:8];bs=len(ii)
 for j,b in enumerate(enc.resblocks):
  a=b.attn;q,l,v=F.linear(b.ln_1(z),a.in_proj_weight,a.in_proj_bias).view(bs,8,3,8,64).permute(2,0,3,1,4)
  logit=(q/8)@l.transpose(-1,-2)+mask;alpha=logit.softmax(-1);last=logit[:,:,6:];p=last[...,:5].softmax(-1);r=last[...,5:].softmax(-1);mass=alpha[:,:,6:,:5].sum(-1,keepdim=True)
  if role=='base':store[ii,j]=t.cat([p,mass],-1)
  else:
   if role in ['p','both']:p=avg[j,...,:5]
   if role in ['m','both']:mass=avg[j,...,5:]
   if role=='shuffle':p=store[perm[ii],j,...,:5]
   alpha[:,:,6:]=t.cat([(mass*p).expand_as(alpha[:,:,6:,:5]),(1-mass)*r],-1)
  z=z+a.out_proj((alpha@v).transpose(1,2).reshape(bs,8,512));z=z+b.mlp(b.ln_2(z))
 return F.normalize(ln(z)[:,7]@proj,dim=-1)
roles=['base','p','m','both','shuffle','same'];banks=[T];chunks=t.arange(len(T),device='cuda').split(512)
for role in roles:
 h=t.cat([text(ii,role)for ii in chunks]);print(role,(h-T).abs().max().item(),(h*T).sum(-1).mean().item(),flush=True)
 if role=='base':
  avg=store.mean(0);assert (h-T).abs().max()<.0002
 banks.append(h)
def infer(x):
 assert x.shape==(1,512)
 return (90*t.stack([(x.expand(23,-1).contiguous()@b.T)[0] for b in banks])).softmax(1)
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
for i,x in enumerate(X):
 mat=infer(x[:1]);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p367.npz',scores=raw,hit=hit,y=y,gain=store.std(0).cpu().numpy());print('done',time.time()-start,flush=True)

