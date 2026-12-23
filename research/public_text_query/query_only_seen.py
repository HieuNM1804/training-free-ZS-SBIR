"""Seen-only choice of nuisance dimension before full benchmark evaluation."""
from pathlib import Path
import sys,json,torch
from text_encoder import FrozenTextEncoder,EXPECTED
from query_only_erasure import QueryOnlyErasure,visual_score
P=Path('/kaggle/working/clip-rank');O=P/'query-only-seen-v2'
@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'strict-seen-development-v2'/dataset
 qd=torch.load(root/'sketch.pt',weights_only=True);gd=torch.load(root/'photo.pt',weights_only=True)
 q=qd['features'].cuda();g=gd['features'].cuda();ql=qd['labels'];gl=gd['labels']
 words=json.loads((P/'words.json').read_text());encoder=FrozenTextEncoder()
 source=encoder.encode(['a sketch of a '+w+'.' for w in words])
 target=encoder.encode(['a photo of a '+w+'.' for w in words])
 method=QueryOnlyErasure(source,target);reports={};saved={}
 for dimension in [0,1,4,16,64,128]:
  transformed=method.transform(q,dimension);aps=[]
  assert torch.equal(transformed[:1],method.transform(q[:1],dimension))
  for lo in range(0,len(q),128):
   order=visual_score(transformed[lo:lo+128],g).argsort(1,descending=True).cpu()
   hits=(gl[order]==ql[lo:lo+len(order),None]).float()
   aps.append((hits.cumsum(1)/torch.arange(1,len(g)+1)*hits).sum(1)/hits.sum(1).clamp_min(1))
  ap=torch.cat(aps);macro=torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()
  reports[str(dimension)]={'micro_mAP':float(ap.mean()*100),'macro_mAP':float(macro*100)}
  saved[str(dimension)]=ap;print(dataset,dimension,reports[str(dimension)],flush=True)
  (O/(dataset+'-progress.json')).write_text(json.dumps(reports))
 encoder.verify();torch.save(saved,O/(dataset+'.pt'))
 torch.save({'basis':method.basis.cpu(),'singular':method.singular},O/(dataset+'-basis.pt'))
 report={'dataset':dataset,'queries':len(q),'gallery':len(g),'reports':reports,'development_only':True,'development_cache':'strict-seen-development-v2','photo_word_scores':False,'checkpoint_parameter_sha256':EXPECTED,'novelty':'low; subspace-removal diagnostic'}
 (O/(dataset+'.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':run(sys.argv[1])
