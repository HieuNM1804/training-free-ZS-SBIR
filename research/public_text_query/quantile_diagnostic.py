from pathlib import Path
import sys,json,torch
P=Path('/kaggle/working/clip-rank');O=P/'public-quantile-diagnostic-v19';O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'public-quantile-text-v19'))
from lean_index import LeanPublicIndex
from lean_projection import project
from quantile_text import QuantileTextRetrieval
sys.path.insert(0,str(P/'contour-occupancy'));import data
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
with torch.inference_mode():
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  classes=json.loads((P/'sketchy/classes.json').read_text())[split]
  data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
  _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del classes
  q=q[:,0].cuda();g=g.cuda();index=LeanPublicIndex.load(P/'public-lean-index-v19'/(split+'-index.pt'))
  model=QuantileTextRetrieval(index,g,1.)
  raw=torch.cat([project(q[i:i+128],index.state['source'],index.state['bias']) for i in range(0,len(q),128)])
  mapped=torch.cat([model.invert(q[i:i+128]) for i in range(0,len(q),128)])
  high=raw>model.x[:,-1];low=raw<model.x[:,0]
  native=raw.argmax(1);transport=mapped.argmax(1)
  oracle=torch.load(P/'public-text-potential-v19'/(split+'.pt'),weights_only=True)
  values=torch.empty_like(oracle['query_candidate_ap']).scatter_(1,oracle['query_candidate_order'],oracle['query_candidate_ap']).cuda()
  report={'split':split,'diagnostic_only':True,'queries':len(q),
   'above_source_gallery_max_fraction':float(high.float().mean()),
   'below_source_gallery_min_fraction':float(low.float().mean()),
   'native_top1_above_gallery_max_fraction':float(high.gather(1,native[:,None]).float().mean()),
   'mapped_top1_above_gallery_max_fraction':float(high.gather(1,transport[:,None]).float().mean()),
   'native_mapped_top1_agreement':float((native==transport).float().mean()),
   'native_single_text_AP':float(values.gather(1,native[:,None]).mean()*100),
   'mapped_single_text_AP':float(values.gather(1,transport[:,None]).mean()*100)}
  (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(report)
