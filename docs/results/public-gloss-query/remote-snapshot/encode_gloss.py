from pathlib import Path
import sys,json,hashlib,re,unicodedata,torch
from torch.nn.functional import normalize
from nltk.corpus import wordnet as wn
P=Path('/kaggle/working/clip-rank');O=P/'public-gloss-query';O.mkdir(exist_ok=True)
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from native_clip import build_model
from prompts import OfflineTokenizer

def digest(model):
 h=hashlib.sha256()
 for x in model.parameters():h.update(x.detach().cpu().numpy().tobytes())
 return h.hexdigest()
@torch.inference_mode()
def run(role):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 reference=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);words=reference['words'];texts=[];matched=0
 prefix='a drawing of a ' if role=='drawing' else 'a photo of the '
 for word in words:
  senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
  gloss=senses[0].definition().split(';')[0] if senses else ''
  gloss=unicodedata.normalize('NFKC',gloss).encode('ascii','ignore').decode()
  texts.append(prefix+word+(', '+gloss if gloss else '')+'.');matched+=bool(gloss)
 jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu');model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
 before=digest(model);assert before=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
 tokenizer=OfflineTokenizer(P);features=[];truncated=0
 for lo in range(0,len(texts),128):
  batch=texts[lo:lo+128];tokens=torch.zeros((len(batch),77),dtype=torch.long)
  for i,text in enumerate(batch):
   pieces=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower());ids=[x.id for part in pieces for x in tokenizer.bpe.tokenize(part)]
   truncated+=len(ids)>75;ids=[49406]+ids[:75]+[49407];tokens[i,:len(ids)]=torch.tensor(ids)
  features.append(normalize(model.encode_text(tokens.cuda()).float(),dim=-1).cpu())
  if lo%4096==0:print(role,lo,flush=True)
 assert before==digest(model)
 torch.save({'words':words,'bank':torch.cat(features)},O/(role+'-bank.pt'))
 (O/(role+'-texts.json')).write_text(json.dumps(texts));(O/(role+'-encode.json')).write_text(json.dumps({'words':len(words),'matched_gloss':matched,'truncated':truncated,'wordnet_version':wn.get_version(),'parameter_hash':before,'texts_sha256':hashlib.sha256(json.dumps(texts).encode()).hexdigest(),'known_target_names':False},indent=2));print('DONE',role,flush=True)
if __name__=='__main__':run(sys.argv[1])
