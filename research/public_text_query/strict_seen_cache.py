"""Build a fixed development-only cache, excluding every current unseen class."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,hashlib,shutil,torch,re
from nltk.corpus import wordnet as wn
from torch.utils.data import DataLoader
from text_encoder import FrozenTextEncoder
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'register-mechanism-audit'));from dataset import Images

@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 splits=json.loads((P/'sketchy/classes.json').read_text())
 excluded=set(splits['sketchy_1']+splits['sketchy_2']+splits['tuberlin'])
 def canonical(name):return re.sub('[^a-z0-9]','',name.lower())
 def senses(name):
  phrase=name.lower().replace('-',' ').replace('_',' ')
  return {s.name() for s in wn.synsets(phrase.replace(' ','_'),pos=wn.NOUN)}
 excluded_canonical={canonical(w) for w in excluded}
 excluded_senses=set().union(*(senses(w) for w in excluded))
 source=Path('/kaggle/input/datasets/b20dccn616nguynhutun')/dataset
 if dataset=='sketchy':source=source/'Sketchy'
 available={d.name for d in (source/'sketch').iterdir() if d.is_dir()}&{d.name for d in (source/'photo').iterdir() if d.is_dir()}
 eligible=sorted(w for w in available if canonical(w) not in excluded_canonical and not senses(w)&excluded_senses)
 selected=sorted(eligible,key=lambda x:hashlib.sha256(('strict-development-v1:'+x).encode()).hexdigest())[:32]
 assert len(selected)==32 and not set(selected)&excluded
 assert not {canonical(w) for w in selected}&excluded_canonical
 assert not set().union(*(senses(w) for w in selected))&excluded_senses
 out=P/'strict-seen-development-v2'/dataset;out.mkdir(parents=True,exist_ok=False)
 encoder=FrozenTextEncoder();manifest={}
 for role,cap in [('photo',128),('sketch',64)]:
  files=[];labels=[]
  for i,name in enumerate(selected):
   paths=[p for p in (source/role/name).iterdir() if p.is_file()]
   paths=sorted(paths,key=lambda p:hashlib.sha256(p.name.encode()).hexdigest())[:cap]
   files+=paths;labels += [i]*len(paths)
  def stage(path):
   target=out/'images'/role/path.parent.name/path.name;target.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(path,target);return str(target)
  with ThreadPoolExecutor(max_workers=32) as pool:local=list(pool.map(stage,files))
  features=[]
  for pixels in DataLoader(Images(local),batch_size=128,num_workers=4,pin_memory=True):
   features.append(torch.nn.functional.normalize(encoder.model.encode_image(pixels.cuda()).float(),dim=1).cpu())
  torch.save({'features':torch.cat(features),'labels':torch.tensor(labels),'paths':local},out/(role+'.pt'))
  manifest[role]=len(local);print('SEEN_CACHE',dataset,role,len(local),flush=True)
 encoder.verify();manifest.update(classes=selected,eligible_count=len(eligible),excluded_count=len(excluded),development_only=True,not_full_benchmark=True,exclusion_scope='all three benchmarks',canonical_overlap=0,wordnet_noun_synset_overlap=0)
 (out/'complete.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run(sys.argv[1])
