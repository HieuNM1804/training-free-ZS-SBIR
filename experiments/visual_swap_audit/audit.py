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
 b=v.transformer.resblocks[-1];att=b.attn
 q,k,_=F.linear(b.ln_1(z)[1:,0],att.in_proj_weight,att.in_proj_bias).chunk(3,-1)
 q0=F.linear(b.ln_1(v.ln_pre(v.class_embedding+v.positional_embedding[0])),att.in_proj_weight[:768],att.in_proj_bias[:768])
 key=k.view(49,12,64).permute(1,2,0);q=q.view(49,12,64).transpose(0,1)
 m=(q.mean(1,True)@key).squeeze(1)/8
 t.testing.assert_close(m,(q@key).mean(1)/8,rtol=2e-5,atol=2e-5)
 a=((q0.view(12,1,64)@key).squeeze(1)/8).softmax(1).double();m=m.double()
 ac=a-a.mean(1,True);mc=m-m.mean(1,True)
 return [float((48**.5)*F.cosine_similarity(ac,mc,dim=-1).mean()),float(ac.norm(dim=1).mean())]
from sampling import select
ids=['/'.join(p.parts[-3:]) for p in sk];rows=select(ids)
with Path(__file__).with_suffix('.jsonl').open('x')as f:
 for j,p in enumerate(rows):
    print(json.dumps([p,check(pixels(sk[p]))]),file=f,flush=True)
print('finished',len(rows))
