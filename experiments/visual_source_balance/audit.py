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
 return encode(v,x,perm)[0].double()
from experiments.one_sketch.paths import encode,PAIRED
from experiments.one_sketch.path_pairs import links
import numpy as np
from sampling import pick
perm=t.randperm(49,generator=t.Generator().manual_seed(42));p=Path(__file__).parent
ids=['/'.join(x.parts[-3:])for x in sk];idx=pick(ids);src=links(phot,sk)
modes=[0,1,4,11,12,13,14,18,21,3]
P=[]
for n,i in enumerate(idx):
 P.append(check(pixels(phot[src[i]])))
 if (n+1)%250==0:print('photo',n+1,flush=True)
P=t.stack(P).transpose(0,1).contiguous();assert P.shape==(18,2500,512)
with (p/'audit.jsonl').open('x')as f:
 for n,i in enumerate(idx):
  Q=check(pixels(sk[i]));score=t.stack([P[b]@Q[a] for a,b in [PAIRED[u] for u in modes]]).numpy()
  off=n//100*100;j=n-off;A=score[:,off:off+100];C=(A.sum(1)-A[:,j])/99-(score.sum(1)-A.sum(1))/2400
  print(json.dumps([i,A.tolist(),C.tolist()]),file=f)
  if (n+1)%250==0:f.flush();print('sketch',n+1,flush=True)
print('finished',len(idx),flush=True)
