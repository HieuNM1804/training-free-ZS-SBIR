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
enc.requires_grad_(False);ln.requires_grad_(False)
V=t.tensor(ids,dtype=t.long,device='cuda');assert V[[0,1710,36]].tolist()==[320,3610,539]

# One vocabulary. All templates have a common noun slot and a common EOT position.
def bank(u):
 out=[]
 for z in V.split(128):
  idx=t.tensor([49406,320,u,539,320,0,269,49407],device='cuda').expand(len(z),8).clone();idx[:,5]=z
  h=(tok[idx]+pos[:8]).transpose(0,1)
  for block in enc.resblocks:
   x=block.ln_1(h);h=h+block.attn(x,x,x,need_weights=False,attn_mask=mask)[0];h=h+block.mlp(block.ln_2(h))
  out.append(ln(h[-1])@proj)
 print('encoded',u);return t.cat(out)
Y=bank(3610);b=ln.bias@proj;R=Y.norm(dim=1);U=Y-b
checks=float((F.normalize(Y,dim=1)-T).abs().max());print('validation',checks,R.mean().item(),R.std().item(),flush=True);assert checks<.0001
D=F.normalize(U,dim=1);scale=R.mean();rcp=1/R-1/R.mean();print('ln',float(b.norm()),flush=True)
def infer(x):
 L=(90*(x@T.T))[0]
 raw=L*(R/scale);order=lambda y,v:t.empty_like(y).scatter_(0,y.argsort(descending=True),v.sort(descending=True).values)
 mu=L.mean();dr=R/scale-1;center=L-mu;red=L+mu*dr;other=L+center*dr
 assert (red+other-L-raw).abs().max()<.00005
 mix=t.stack([L,red,other,raw,order(raw,L),order(L,raw),order(other,L)])
 return mix.softmax(1),[float(mu),float((mu*dr).std()),float((center*dr).std()),float(L.std()),float(R[L.argmax()]),float(R[raw.argmax()])]
summ=[]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
gaps=[];ratio=[]
for i,x in enumerate(X):
 mat,aux=infer(x);summ.append(aux);ratio.append(mat.max(1).values.cpu().numpy());ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 truth=int(y[i]);labs=g[order[0]];pos=order[0][labs==truth][0];neg=order[0][labs!=truth][0];gaps.append((mat@(P[pos]-P[neg])).cpu().numpy())
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p500.npz',scores=raw,hit=hit,y=y,gaps=gaps,ratios=ratio,summ=summ,checks=checks,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',time.time()-start,flush=True)