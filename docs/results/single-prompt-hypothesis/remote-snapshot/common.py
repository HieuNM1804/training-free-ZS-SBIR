from pathlib import Path
import hashlib,json,sys
import torch
import torch.nn.functional as F
P=Path('/kaggle/working/clip-rank');O=P/'sketch-text-query';O.mkdir(exist_ok=True)
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'contour-occupancy')]
import data
from native_clip import build_model
from prompts import OfflineTokenizer
HASH='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
@torch.inference_mode()
def load_model():
 jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
 assert digest(model)==HASH
 return model,OfflineTokenizer(P)
class TextCache:
 def __init__(self,model,tokenizer):self.model=model;self.tokenizer=tokenizer;self.cache={};self.count=0
 @torch.inference_mode()
 def encode(self,sentences):
  new=list(dict.fromkeys(s for s in sentences if s not in self.cache))
  for lo in range(0,len(new),128):
   ss=new[lo:lo+128];tokens=self.tokenizer(ss).cuda()
   features=F.normalize(self.model.encode_text(tokens).float(),dim=-1).cpu()
   for s,f in zip(ss,features):self.cache[s]=f
   self.count+=len(ss)
  return torch.stack([self.cache[s] for s in sentences])
def dataset(split):
 classes=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 qp,ql,q=data.load('sketch',classes);gp,gl,g=data.load('photo',classes)
 return classes,qp,ql,q[:,0].cuda(),gp,gl,g.cuda()
def canon(x):return x.lower().replace('_',' ').replace('-',' ')
