"""Select scalar settings on development classes only, not unseen benchmarks."""
from pathlib import Path
import sys,json,torch
from text_encoder import FrozenTextEncoder
from lean_projection import project
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-calibration-v1'

@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'strict-seen-development'/dataset
 assert (root/'complete.json').exists()
 qdata=torch.load(root/'sketch.pt',weights_only=True);gdata=torch.load(root/'photo.pt',weights_only=True)
 q=qdata['features'].cuda();g=gdata['features'].cuda();ql=qdata['labels'];gl=gdata['labels']
 words=json.loads((P/'words.json').read_text());encoder=FrozenTextEncoder()
 source=encoder.encode(['a sketch of a '+w+'.' for w in words]).double()
 target=encoder.encode(['a photo of a '+w+'.' for w in words]).double()
 qs=project(q,source);gs=project(g,target)
 reports={};saved={};rank=torch.arange(1,len(g)+1)
 for photo_scale in [25,50,100,200]:
  table=(photo_scale*gs).log_softmax(1)
  for query_scale in [25,50,100,200]:
   key=f'photo{photo_scale}_query{query_scale}';aps=[]
   for lo in range(0,len(q),16):
    scores=(table[None,:,:]+query_scale*qs[lo:lo+16,None,:]).amax(2)
    order=scores.argsort(1,descending=True).cpu()
    hits=(gl[order]==ql[lo:lo+len(order),None]).float()
    aps.append((hits.cumsum(1)/rank*hits).sum(1)/hits.sum(1).clamp_min(1))
   ap=torch.cat(aps);macro=torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()
   reports[key]={'micro_mAP':float(ap.mean()*100),'macro_mAP':float(macro*100),'photo_scale':photo_scale,'query_scale':query_scale}
   saved[key]=ap;print(dataset,key,reports[key],flush=True)
   (O/(dataset+'-progress.json')).write_text(json.dumps(reports))
 encoder.verify();torch.save(saved,O/(dataset+'.pt'))
 (O/(dataset+'.json')).write_text(json.dumps({'dataset':dataset,'queries':len(q),'gallery':len(g),'reports':reports,'development_only':True,'class_selection':json.loads((root/'complete.json').read_text())},indent=2))
if __name__=='__main__':run(sys.argv[1])
