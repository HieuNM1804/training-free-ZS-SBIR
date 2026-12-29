import hashlib,json,numpy as np,torch as t,sys
from torch.nn import functional as F
from pathlib import Path
from experiments.one_sketch.visual import VisionTransformer
t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);I=np.arange(k,83,2);m=json.loads(Path('cache.json').read_text());ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==m['sha']
w=t.jit.load(str(ck),map_location='cpu').state_dict();V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({n[7:]:x for n,x in w.items() if n.startswith('visual.')});V=V.eval().requires_grad_(False).float().cuda();del w
def load(s):
 p=Path(s+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[s][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,2,50,768)).cuda()
L=t.arange(49,device='cuda');u=t.cat([L[L%7<6],L[:42]]);v=t.cat([L[L%7<6]+1,L[:42]+7]);perm=t.randperm(49,device='cuda');checks=[]
def analyze(x,b):
 a=b.attn;h=b.ln_1(x);q,key,val=F.linear(h,a.in_proj_weight,a.in_proj_bias).reshape(len(x),50,3,12,64).permute(2,0,3,1,4)
 att=((q@key.transpose(2,3))/8).softmax(3);r=att@val;z=att@key
 msg=a.out_proj(r.transpose(1,2).flatten(2));ref=b.attention(h.transpose(0,1)).transpose(0,1);checks.append((msg-ref).norm(dim=2).div(ref.norm(dim=2)).max())
 f=x+ref;g=b.mlp(b.ln_2(f));cols=[]
 for i,j in [(u+1,v+1),(perm[u]+1,perm[v]+1)]:
  def d(x):return x[...,i,:]-x[...,j,:]
  def neg(x,y):return ((d(x)*d(y)).sum(-1)<0).float().flatten(1).mean(1)
  def ratio(x,y):return d(x+y).square().sum((1,2))/d(x).square().sum((1,2))
  cols.append(t.stack([neg(q,z),neg(q,r),neg(x,ref),neg(f,g),ratio(x,ref),ratio(f,g)],1))
 return t.stack(cols,1)
results={}
for key0 in ('photo','ref'):
 z0=load(key0);assert len(z0)==len(I)*(16 if key0=='photo' else 32)
 out=[]
 for h0 in (0,1):
  b0=V.transformer.resblocks[10+h0];out.append(t.cat([analyze(x,b0) for x in z0[:,h0].split(16)]))
 results[key0]=t.stack(out,1).cpu().numpy();print(key0,len(z0),flush=True)
err=t.stack(checks).max().item();print('MHA relative L2',err);assert err<5.e-5
np.savez_compressed('p715.npz',ids=I,err=err,hashes=[m['photo'][0],m['ref'][0],m['refsha'],m['sha']],**results);print('done')
