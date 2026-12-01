"""Original-image cache reconstruction; annotations only select evaluation split."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,os,shutil,time,torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from text_encoder import FrozenTextEncoder
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'register-mechanism-audit'))
from dataset import Images

@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 config=json.loads((P/'sketchy/classes.json').read_text())
 names=sorted(set(config['sketchy_1']+config['sketchy_2'])) if dataset=='sketchy' else config['tuberlin']
 source=Path('/kaggle/input/datasets/b20dccn616nguynhutun')/dataset
 if dataset=='sketchy':source=source/'Sketchy'
 out=P/dataset;out.mkdir(exist_ok=True);staged=out/'original-input'
 enc=FrozenTextEncoder();started=time.time();records=[]
 for role in ['photo','sketch']:
  paths=sorted(p for name in names for p in (source/role/name).iterdir() if p.is_file())
  for name in names:(staged/role/name).mkdir(parents=True,exist_ok=True)
  def stage(path):
   target=staged/role/path.parent.name/path.name
   if not target.exists():shutil.copyfile(path,target)
   assert target.stat().st_size==path.stat().st_size
   return str(target)
  with ThreadPoolExecutor(max_workers=32) as pool:local=list(pool.map(stage,paths))
  print('STAGED',dataset,role,len(local),flush=True)
  for shard in range(4):
   selected=local[len(local)*shard//4:len(local)*(shard+1)//4];features=[]
   for step,pixels in enumerate(DataLoader(Images(selected),batch_size=128,num_workers=4,pin_memory=True)):
    features.append(normalize(enc.model.encode_image(pixels.cuda()).float(),dim=1).cpu())
    if step%30==0:print('ENCODING',dataset,role,shard,step,flush=True)
   values=torch.cat(features)
   torch.save((selected,values,values if role=='sketch' else None),out/f'tu-{role}-{shard}.pt')
   records.append({'role':role,'shard':shard,'count':len(values)})
 link=out/'input'
 if not link.exists():link.symlink_to(staged,target_is_directory=True)
 enc.verify();assert not torch.is_grad_enabled()
 (out/'strict-cache-complete.json').write_text(json.dumps({'records':records,'seconds':time.time()-started,'original_only':True,'compatibility_second_slot_duplicates_original':True}))
 print('CACHE_COMPLETE',dataset,flush=True)
if __name__=='__main__':run(sys.argv[1])
