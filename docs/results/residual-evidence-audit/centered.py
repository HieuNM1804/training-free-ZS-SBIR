from pathlib import Path
import json,sys
import torch
from torch.nn import functional as F
P=Path('/kaggle/working/clip-rank');O=P/'residual-evidence-audit';sys.path.insert(0,str(O))
from study import read,CK
from native_clip import build_model
@torch.inference_mode()
def run(split):
 torch.manual_seed(42);torch.set_num_threads(1);cats=json.loads((P/'classes.json').read_text())[split]
 original=torch.jit.load(CK,map_location='cpu');model=build_model(original.state_dict()).cuda().eval();model.requires_grad_(False);del original
 scope={};exec((P/'export.py').read_text().split('\npt = ')[0],scope)
 banks={}
 for role,fmt in [('sketch','a drawing of a {}.'),('photo','a photo of the {}.')]:
  seq=scope['tokenizer']([fmt.format(c) for c in cats])['input_ids'];ids=torch.zeros(len(seq),77,device='cuda',dtype=torch.long)
  for i,row in enumerate(seq):ids[i,:len(row)]=torch.tensor(row,device='cuda')
  banks[role]=F.normalize(model.encode_text(ids).float(),dim=-1)
 gh,_,gy=read('photo',cats);qh,_,qy=read('sketch',cats);v=model.visual
 def project(x):return F.normalize((v.ln_post(x.half())@v.proj).float(),dim=-1)
 records=[]
 for l in range(1,13):
  q=qh[:,l].cuda().float();g=gh[:,l].cuda().float();center=g.mean(0,keepdim=True)
  for mode in ('native','gallery_centered'):
   qx=project(q if mode=='native' else q-center);gx=project(g if mode=='native' else g-center)
   qp=(qx@banks['sketch'].T).argmax(1);gp=(gx@banks['photo'].T).argmax(1)
   records.append(dict(layer=l,mode=mode,sketch_accuracy=float(qp.eq(qy).float().mean()*100),photo_accuracy=float(gp.eq(gy).float().mean()*100),sketch_distinct_predictions=int(qp.unique().numel()),photo_distinct_predictions=int(gp.unique().numel())))
 out=dict(split=split,diagnostic_only=True,queries=len(qy),gallery=len(gy),rows=records);(O/f'centered-{split}.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':run(sys.argv[1])
