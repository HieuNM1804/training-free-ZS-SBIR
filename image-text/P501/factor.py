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
n=ref['nq'];assert n==(14179,12694)[k];q=np.memmap(old/'posterior_q.bin','<f4','r',shape=(n,len(T)))
# Recover unit-sphere ordering from saved DD posteriors, never mix queries.
w0=e['w'][e['q']];out=[];b0=t.nn.functional.normalize(T.mean(0),dim=0)
G=t.stack([1/R,R,T@b0,T@F.normalize(b,dim=0),(Y-Y.mean(0)).norm(dim=1),T@F.normalize(Y.mean(0),dim=0)]).double()
for j in range(0,n,96):
 a=t.tensor(q[j:j+96],device='cuda');b=t.tensor(w0[j:j+96],device='cuda').long();s=a.gather(1,b.clamp_min(0)[:,None]);high=a>s
 c=G[:,b.clamp_min(0)][:,:,None];diff=G[:,None,:]-c;L=(high&(diff>=0)).sum(2);H=(high&(diff<=0)).sum(2)
 out.append(t.cat([(1+high.sum(1))[:,None],(1+t.minimum(L,H)).T],1).cpu().numpy())
print('rank finished',len(q),flush=True);np.savez_compressed('p501.npz',obs=np.concatenate(out),y=e['q'],wi=w0,psha=ref['psha'],qsha=ref['qsha'],checks=checks);print('done',flush=True)