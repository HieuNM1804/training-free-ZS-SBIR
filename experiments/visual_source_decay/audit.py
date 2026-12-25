"""Evaluator-only matched source check. No labels passed to an encoder, no rankings."""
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
v.cuda();t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def check(rgb,model=v):
 x=(t.as_tensor(rgb.copy()).permute(2,0,1).contiguous().float()[None]/255-t.tensor(CLIP_MEAN)[:,None,None])/t.tensor(CLIP_STD)[:,None,None]
 return encode(model,x.cuda(),perm.cuda())[0].double()
from experiments.one_sketch.paths import encode,PAIRED
from experiments.one_sketch.path_pairs import links
import numpy as np
import re,hashlib
def pick(ids):
 groups={}
 for i,f in enumerate(ids):groups.setdefault(re.sub(r'-[0-9]+\.png$','',f),[]).append(i)
 out=[min(groups[g],key=lambda i:hashlib.sha256(('42'+ids[i]).encode()).digest())for g in sorted(groups)]
 assert len(out)==2500 and all(len(set(ids[k].split('/')[1]for k in out[j:j+100]))==1 for j in range(0,2500,100));return out

perm=t.randperm(49,generator=t.Generator().manual_seed(42));p=Path(__file__).parent
ids=['/'.join(x.parts[-3:])for x in sk];idx=pick(ids);src=links(phot,sk)
modes=[0,1,4,5,6,7,8,9,11,12]
P=t.stack([check(pixels(phot[src[i]])) for i in idx]).transpose(0,1).contiguous()
assert P.shape==(11,2500,512);print('photos',flush=True)
ans=[]; ii,jj=np.triu_indices(100,1)
for c in range(25):
 scores=[]
 for i in idx[100*c:100*c+100]:
  Q=check(pixels(sk[i]));scores.append(t.stack([P[b]@Q[a] for a,b in [PAIRED[j]for j in modes]]).cpu().numpy())
 z=np.stack(scores,1);A=z[:,:,100*c:100*c+100];ref=(z.sum(2)-A.sum(2))/2400
 centered=A-ref[:,:,None];x=centered[:,ii,ii]-centered[:,ii,jj];y=centered[:,jj,jj]-centered[:,jj,ii];m=(x+y)/2
 u=(centered[:,ii,ii]+centered[:,jj,jj])/2;b=(centered[:,ii,jj]+centered[:,jj,ii])/2
 np.testing.assert_allclose(m,u-b,atol=1e-12);up=m>m[1];du=u-u[1];db=b-b[1]
 avg=lambda a:a.mean(1)
 ans.append(np.stack([avg((m>0)+.5*(m==0)),avg(m),avg(u),avg(b),avg((x>0)&(y>0)),avg(up),avg(du*up),avg(-db*up),avg(m<m[1]),avg((x>0)*.5+(y>0)*.5)],1))
 if c%5==4:print('classes',c+1,flush=True)
np.savez_compressed(p/'agg.npz',data=np.stack(ans),n=np.array(idx));print('complete',flush=True)
