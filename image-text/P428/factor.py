"""P428. Labels for evaluation only. All raw states from P351 and all photos P308."""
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
enc.requires_grad_(False);ln.requires_grad_(False)

t.manual_seed(42)
E=tok[seq[:,5]]
def code(u,mode):
 z=tok[seq[:1]].expand(len(u),-1,-1).clone();z[:,2]=tok[mode];z[:,5]=u
 h=(z+pos[:8]).transpose(0,1)
 for b in enc.resblocks:
  a=b.ln_1(h);h=h+b.attn(a,a,a,need_weights=False,attn_mask=mask)[0];h=h+b.mlp(b.ln_2(h))
 return F.normalize(ln(h[7])@proj,dim=-1)
def change(u):return code(u,1125)-code(u,3610)
bank=lambda t0:t.cat([code(u,t0) for u in E.split(512)])
orig=bank(3610);err=float(abs(orig-T).max());print('orig',err,flush=True);assert err<2e-4
D=bank(1125)-orig;common=change(E.mean(0,keepdim=True));shuf=E[perm];checks=[]
def infer(x):
 assert x.shape==(1,512)
 q=(90*(x.expand(23,-1).contiguous()@T.T)[:1]).softmax(1)
 d,p=change(t.cat([q@E,q@shuf])).split(1);lin=q@D;top=D[q.argmax(1)]
 checks.append(t.stack([d.norm(),p.norm(),lin.norm(),top.norm(),common.norm(),F.cosine_similarity(d,lin)[0],F.cosine_similarity(d,common)[0]]).cpu().numpy())
 h=F.normalize(x+t.cat([d,-d,common,lin,top,p]),dim=-1)
 return t.cat([q,(90*(h@T.T)).softmax(1)])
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
np.savez_compressed('p428.npz',scores=raw,hit=hit,y=y,err=err,gain=np.array(checks),valid=(w>=0));print('done',time.time()-start,flush=True)

