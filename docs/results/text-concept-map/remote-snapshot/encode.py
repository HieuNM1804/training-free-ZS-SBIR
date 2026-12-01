from pathlib import Path
import sys,json,hashlib
import torch
import torch.nn.functional as F
P=Path('/kaggle/working/clip-rank');O=P/'text-concept-map';O.mkdir(exist_ok=True)
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from native_clip import build_model
from prompts import OfflineTokenizer
@torch.inference_mode()
def main():
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
 def digest():
  h=hashlib.sha256()
  for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
  return h.hexdigest()
 before=digest();words=json.loads((P/'words.json').read_text());classes=json.loads((P/'sketchy/classes.json').read_text());words=list(dict.fromkeys(words+[c.lower().replace('_',' ').replace('-',' ') for row in classes.values() for c in row]));tok=OfflineTokenizer(P)
 templates={'drawing':['a drawing of a {}.'],'photo':['a photo of the {}.']}
 banks={}
 for role,ts in templates.items():
  rows=[]
  for template in ts:
   tokens=tok([template.format(w) for w in words]);rows.append(torch.cat([F.normalize(model.encode_text(x.cuda()).float(),dim=1).cpu() for x in tokens.split(128)]))
  banks[role]=torch.stack(rows)
 assert before==digest()=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
 banks['words']=words;torch.save(banks,O/'banks.pt');(O/'encode.json').write_text(json.dumps({'templates':templates,'parameter_hash':before,'training':False,'gradients':False},indent=2))
if __name__=='__main__':main()
