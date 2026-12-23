"""Frozen public text encoding without benchmark annotations."""
from pathlib import Path
import sys,hashlib,re,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank')
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from native_clip import build_model
from prompts import OfflineTokenizer
EXPECTED='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
class FrozenTextEncoder:
 def __init__(self):
  jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
  self.model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
  self.tokenizer=OfflineTokenizer(P);self.truncated=0
  assert digest(self.model)==EXPECTED
 @torch.inference_mode()
 def encode(self,sentences):
  results=[]
  for lo in range(0,len(sentences),128):
   batch=sentences[lo:lo+128];ids=torch.zeros((len(batch),77),dtype=torch.long)
   for i,s in enumerate(batch):
    parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",s.lower())
    seq=[token.id for part in parts for token in self.tokenizer.bpe.tokenize(part)]
    self.truncated+=len(seq)>75;seq=[49406]+seq[:75]+[49407];ids[i,:len(seq)]=torch.tensor(seq)
   results.append(normalize(self.model.encode_text(ids.cuda()).float(),dim=-1))
  return torch.cat(results)
 def verify(self):assert digest(self.model)==EXPECTED
