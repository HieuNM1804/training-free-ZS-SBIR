import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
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
  out.append(F.normalize(ln(h[-1])@proj,dim=-1))
 print('encoded',u);return t.cat(out)
O=bank(1125);W=bank(5269);v=len(V);n=ref['nq'];base=old;m=ref
assert n==(14179,12694)[k] and t.isfinite(O+W).all()
D=T.double()-T.double().mean(0);inv=t.linalg.pinv(D)
def orth(q):
 q=q.double()-q.double().mean(0);r=F.normalize(q-D*((D*q).sum(1)/D.square().sum(1))[:,None]);assert (D*r).sum(1).abs().max()<1e-10;return r
B=t.cat([orth(O),orth(W),O,W],0).double();t.save(B.float(),'context483.pt')
assert (D.T@inv.T-t.eye(512,device='cuda')).abs().max()<1e-9
q=np.memmap(base/'posterior_q.bin','<f4','r',shape=(n,v))
def project(P):
 z=P.double().log();z-=z.mean(1,keepdim=True);x=z@inv.T
 assert (x@D.T-z).abs().max()<1e-3
 return (x@B.T).chunk(4,1)
z=np.load(base/'eval.npz');y=z['q'];w=z['w'][y];words=t.tensor(z['w'],device='cuda').clamp_min(0)
res=[];off=t.arange(-16,17,device='cuda');off=off[off!=0]
for i in range(0,n,32):
 P=t.tensor(q[i:i+32],device='cuda');assert P.min()>0
 A=project(P);a=P.argsort(1,descending=True);r=a.argsort(1)[:,words];order=a.gather(1,(r[:,:,None]+off).clamp(0,v-1).flatten(1)).view(*r.shape,32)
 def auc(x):
  d=x[:,words,None]-x.gather(1,order.flatten(1)).view_as(order)
  return 2*(d>0).sum(2)+(d==0).sum(2)
 ranks=t.stack([(P>P[:,j,None]).sum(1)+1 for j in words],1)
 res.append(t.stack([ranks,r+1,*[auc(x) for x in A],*[x.argsort(1,descending=True).argsort(1)[:,words]+1 for x in A]],2).cpu().numpy())
 if i%2048==0:print(i,n)
res=np.concatenate(res);assert res.max()<=v
np.savez_compressed('p483.npz',res=res.astype('<u2'),w=w,y=y,qsha=m['qsha'],model=m['model'],bank=sha256(B.cpu().numpy().tobytes()).hexdigest());print('done',n)
