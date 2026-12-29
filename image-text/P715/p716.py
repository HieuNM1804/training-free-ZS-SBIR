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

i,j=t.triu_indices(49,49,1,device='cuda');adj=(i//7-j//7).abs()+(i%7-j%7).abs()==1
assert adj.sum()==84 and (~adj).sum()==1092

def analyze(x,b):
 y=b.attention(b.ln_1(x).transpose(0,1)).transpose(0,1)
 def diff(a):return (a[:,1+i]-a[:,1+j]).double()
 dx,dy=diff(x),diff(y);d=dx.square().sum(-1);cross=(dx*dy).sum(-1);c=2*cross+dy.square().sum(-1)
 assert d.min()>0
 f=t.stack([(cross<0).double(),(c<0).double(),-c/d,d.log()],2)
 a=f[:,adj];g=f[:,~adj];z,o=g[:,:,3].sort(1);h=a[:,:,3].contiguous();r=t.searchsorted(z,h).clamp(1,z.shape[1]-1)
 def take(pos):return g.gather(1,o.gather(1,pos)[:,:,None].expand(-1,-1,4))
 lo=take(r-1);hi=take(r);w=((h-lo[:,:,3])/(hi[:,:,3]-lo[:,:,3]).clamp_min(1e-14)).clamp(0,1)
 delta=a-t.lerp(lo,hi,w[:,:,None]);out=[a.mean(1),g.mean(1)]
 for eps in (1.05,1.01):
  ok=(lo[:,:,3]<=h)&(h<=hi[:,:,3])&(t.maximum(h-lo[:,:,3],hi[:,:,3]-h)<=np.log(eps));checks.append((delta[:,:,3]*ok).abs().max());out.append(t.cat([(delta[:,:,:3]*ok[:,:,None]).sum(1),ok.sum(1,keepdim=True)],1))
 return t.stack(out,1)
results={}
for key0 in ('photo','ref'):
 z0=load(key0);assert len(z0)==len(I)*(16 if key0=='photo' else 32)
 out=[]
 for h0 in (0,1):
  b0=V.transformer.resblocks[10+h0];out.append(t.cat([analyze(x,b0) for x in z0[:,h0].split(16)]))
 results[key0]=t.stack(out,1).cpu().numpy();print(key0,len(z0),flush=True)
err=t.stack(checks).max().item();print('interpolation',err);assert err<1.e-9
np.savez_compressed('p716.npz',ids=I,err=err,hashes=[m['photo'][0],m['ref'][0],m['refsha'],m['sha']],**results);print('done')
