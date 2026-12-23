from pathlib import Path
import sys,json,torch
from text_encoder import FrozenTextEncoder
from lean_projection import project
from strict_text_index import FixedTextQuery
from strict_partial_transport import PartialTextTransport,transport_cost
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-transport-v1'
@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 a=torch.ones((3,1),device='cuda');cost=torch.tensor([0.,.2,1.],device='cuda')[:,None,None]
 actual=transport_cost(a,a,cost);exact=.65*(1-torch.exp(-cost.flatten()/.65))
 fixture=float((actual-exact).abs().max());assert fixture<1e-6
 root=P/'strict-seen-development'/dataset
 qd=torch.load(root/'sketch.pt',weights_only=True);gd=torch.load(root/'photo.pt',weights_only=True)
 qi=torch.cat([(qd['labels']==c).nonzero().flatten()[:8] for c in qd['labels'].unique()])
 gi=torch.cat([(gd['labels']==c).nonzero().flatten()[:32] for c in gd['labels'].unique()])
 q=qd['features'][qi].cuda();g=gd['features'][gi].cuda();ql=qd['labels'][qi];gl=gd['labels'][gi]
 words=json.loads((P/'words.json').read_text());enc=FrozenTextEncoder()
 cfg=json.loads((P/'strict-seen-language-v1/selected.json').read_text())
 source=enc.encode([cfg['source_prompt'].format(w) for w in words]);target=enc.encode([cfg['target_prompt'].format(w) for w in words])
 baseline=FixedTextQuery(source,target);model=PartialTextTransport(source,target)
 table=baseline.encode_photos(g);distribution=model.encode_photos(g)
 reports={};saved={};rank=torch.arange(1,len(g)+1)
 for name in ['baseline','partial_transport']:
  score=baseline.score(q,table,601) if name=='baseline' else model.score(q,distribution)
  if name=='partial_transport':
   sample=model.score(q[:3],model.encode_photos(g[:17]))
   error=float((sample-score[:3,:17]).abs().max());assert error<1e-6
  else:error=0.
  order=score.argsort(1,descending=True).cpu();hits=(gl[order]==ql[:,None]).float()
  ap=(hits.cumsum(1)/rank*hits).sum(1)/hits.sum(1).clamp_min(1)
  saved[name]=ap;reports[name]={'macro_mAP':float(torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()*100),'pair_score_partition_error':error}
  print(dataset,name,reports[name],flush=True)
 enc.verify();torch.save(saved,O/(dataset+'.pt'))
 (O/(dataset+'.json')).write_text(json.dumps({'dataset':dataset,'queries':len(q),'gallery':len(g),'reports':reports,'development_pilot_only':True,'scalar_closed_form_error':fixture},indent=2))
if __name__=='__main__':run(sys.argv[1])
