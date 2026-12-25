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
 for b in v.transformer.resblocks[:10]:z=b(z)
 b=v.transformer.resblocks[10];eps=v.transformer.resblocks[11].ln_1.eps
 u=z+b.attention(b.ln_1(z));w=u+b.mlp(b.ln_2(u))
 def unit(p):
    q=p[1:,0].double();c=q-q.mean(-1,True)
    return F.normalize(t.cat([c,t.full_like(c[:,:1],(c.shape[1]*eps)**.5)],1),dim=1)
 x,y,z=map(unit,[z,u,w]);a=y-(y*x).sum(1,True)*x
 g=(z*a).sum(1);s=a.square().sum(1)
 t.testing.assert_close(s,(a*y).sum(1));assert (a*x).sum(1).abs().max()<1e-12 and s.sum()>0
 return [float(g.sum()/s.sum()),float(s.sum()),float((g<=0).double().mean())]
from sampling import select
ids=['/'.join(p.parts[-3:]) for p in sk];rows=select(ids)
with Path(__file__).with_suffix('.jsonl').open('x')as f:
 for j,p in enumerate(rows):
    print(json.dumps([p,check(pixels(sk[p]))]),file=f,flush=True)
print('finished',len(rows))

