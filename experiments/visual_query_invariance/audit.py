"""Kaggle CPU invariants only. No labels passed to an encoder, no rankings."""
from experiments.one_sketch.evaluate import ext1_paths,pixels,data
from experiments.one_sketch.worker import VisionTransformer,CHECKPOINT_SHA,CLIP_MEAN,CLIP_STD
from pathlib import Path
import torch as t, torch.nn.functional as F,json,hashlib
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))

t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert hashlib.sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
v=VisionTransformer(224,32,768,12,12,512)
v.load_state_dict({k[7:]:x for k,x in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')},strict=True)
v=v.float().eval().requires_grad_(False)
phot,sk=ext1_paths(sorted(data.UNSEEN_CLASSES['sketchy_1']),True)
def check(rgb):
 x=(t.as_tensor(rgb.copy()).permute(2,0,1).contiguous().float()[None]/255-t.tensor(CLIP_MEAN)[:,None,None])/t.tensor(CLIP_STD)[:,None,None]
 z=v.conv1(x).flatten(2).transpose(1,2)
 z=v.ln_pre(t.cat([v.class_embedding.expand(1,1,-1),z],1)+v.positional_embedding).transpose(0,1)
 for b in v.transformer.resblocks[:11]:z=b(z)
 b=v.transformer.resblocks[-1];a=b.attn;W,K,_=a.in_proj_weight.double().chunk(3);B=a.in_proj_bias.double()[:768]
 g=b.ln_1.weight.double();o=b.ln_1.bias.double()
 u=lambda z:F.layer_norm(z.double(),(768,),eps=b.ln_1.eps)
 c=u(v.ln_pre(v.class_embedding+v.positional_embedding[0]));d=u(z[0,0])
 key=F.linear(u(z[1:,0])*g+o,K).view(49,12,64).transpose(0,1)
 H=key@W.view(12,64,768)*g/8;H=H-H.mean(-1,True)
 l=key@F.linear(o,W,B).reshape(12,64,1)/8;l=l.squeeze(-1)
 q=F.linear(c*g+o,W,B).reshape(12,64,1);base=(key@q).squeeze(-1)/8
 assert (base-l-H@c).abs().max()<1.e-8
 dyn=l+H@d
 i,j=t.triu_indices(49,49,offset=1);gap=lambda v:v[:,i]-v[:,j]
 f=gap(base);x=gap(dyn);b0=gap(l);m=f.abs();flip=(f*x<0).double()
 def effect(mat):
  dist=t.cdist(mat,mat)[:,i,j];assert dist.min()>0 and m.min()>0
  ix=m.argsort(1);r=(m/dist).gather(1,ix);z=flip.gather(1,ix);out=[]
  for a,b in zip(t.tensor_split(r,10,1),t.tensor_split(z,10,1)):
   k=a.shape[1]//4;w=b.gather(1,a.argsort(1));out.append(w[:,:k].mean()-w[:,-k:].mean())
  return t.stack(out).mean().item()
 return [effect(H),effect(key),flip.mean().item()-(b0*x<0).double().mean().item(),flip.mean().item()]
from sampling import select
ids=['/'.join(p.parts[-3:]) for p in sk];rows=select(ids)
with Path(__file__).with_suffix('.jsonl').open('x')as f:
 for j,p in enumerate(rows):
    print(json.dumps([p,check(pixels(sk[p]))]),file=f,flush=True)
print('finished',len(rows))

