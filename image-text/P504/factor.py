"""P504. Labels for evaluation only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
import base64,torch.nn.functional as F
sys.path.insert(0,str(base.parent));from experiments.one_sketch.paths import IDBITS,IDSHA
from experiments.one_sketch.visual import Transformer,LayerNorm
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4');assert sha256(ids.tobytes()).hexdigest()==IDSHA
sd=t.jit.load(str(ck),map_location='cpu').state_dict();mask=t.full((12,12),float('-inf'),device='cuda').triu_(1)
enc=Transformer(512,12,8,mask);enc.load_state_dict({a[12:]:b for a,b in sd.items() if a.startswith('transformer.')});enc=enc.eval().cuda()
ln=LayerNorm(512);ln.load_state_dict({a[9:]:b for a,b in sd.items() if a.startswith('ln_final.')});ln=ln.cuda()
tok,pos,proj=[sd[a].float().cuda() for a in ('token_embedding.weight','positional_embedding','text_projection')];del sd
enc.requires_grad_(False);ln.requires_grad_(False)
V=t.tensor(ids,dtype=t.long,device='cuda');assert V[[0,1710,36]].tolist()==[320,3610,539]
R=t.tensor([[5970,136],[298,31],[87,23166]],device='cuda');L=V[R]
def relation(x,pairs):
 # Input pairs are vocabulary indices. Both orders, identical slots and token counts.
 j=len(pairs);idx=t.tensor([49406,320,3610,539,320,0,0,0,320,0,269,49407],device='cuda').expand(3,2,j,12).clone()
 idx[:,:,:,6:8]=L[:,None,None,:];idx[:,0,:,5]=idx[:,1,:,9]=V[pairs[:,0]];idx[:,0,:,9]=idx[:,1,:,5]=V[pairs[:,1]]
 h=(tok[idx.reshape(-1,12)]+pos[:12]).transpose(0,1)
 for b in enc.resblocks:
  a=b.ln_1(h);h=h+b.attn(a,a,a,need_weights=False,attn_mask=mask)[0];h=h+b.mlp(b.ln_2(h))
 text=F.normalize(ln(h[-1])@proj,dim=-1).view(3,2,j,512)
 return ((text[:,0]-text[:,1])*x).sum(-1)
H=[];values=[];start=time.time()
# A reversal difference M(A,B) can be written as two unary terms and the cycle through a third word C.
for i,v in enumerate(X):
 x=v[:1];order=(x.expand(23,-1).contiguous()@T.T)[0].topk(32).indices
 pair=order.view(16,2);a,b=pair.T
 c=a.roll(8);d=b.roll(8)
 triple=t.cat([pair,*[t.stack([q,r],1) for r in (c,d)for q in (a,b)]])
 assert (triple[:,0]!=triple[:,1]).all()
 E=relation(x,triple).view(3,5,16);values.append(t.stack([E[:,0],E[:,1]-E[:,2],E[:,3]-E[:,4]],dim=0).cpu());H.append(order.cpu())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p504.npz',h=t.stack(H).numpy(),values=t.stack(values).numpy(),y=y,w=w,rel=L.cpu().numpy(),idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',time.time()-start,flush=True)