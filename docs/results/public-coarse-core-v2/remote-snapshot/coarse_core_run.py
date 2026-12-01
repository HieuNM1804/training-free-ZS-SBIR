"""A common, minimal public-text baseline and one source-abstraction mechanism."""
from pathlib import Path
from dataclasses import asdict
import sys,json,torch
from best_index import Configuration
from public_method import MethodConfiguration,PublicTextMethod
from stable_coarsening import StableCoarseningStudy
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-coarse-core-v2'
sys.path.insert(0,str(P/'contour-occupancy'));import data

@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();enc=FrozenTextEncoder()
 db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True)
 pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];reports={};arrays={};assets={}
 for size in [32,64]:
  cfg=MethodConfiguration(retrieval=Configuration(size=size,pool=512,lexical_filter='nouns',
     source_prompt='a sketch of a {}.',target_prompt='a photo of a {}.',
     correction_strength=.5,photo_scale=100.,hypotheses=16,query_prior=1.))
  base=PublicTextMethod(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,cfg)
  study=StableCoarseningStudy(base,g,enc,cfg,5)
  methods=[('native',base,base.metadata)]+[(f'coarse_{t}',*study.build(t)) for t in [0.,.02,.05]]
  for name,method,metadata in methods:
   key=f'size{size}_{name}';sample=q[torch.linspace(0,len(q)-1,64).long().cuda()]
   score=method.score(sample)
   assert torch.equal(score,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
   assert torch.equal(score,method.score(sample.flip(0)).flip(0))
   ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
   reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),
       'singleton_error':0.,'query_order_error':0.,**check}
   arrays[key+'_ap']=ap;arrays[key+'_precision']=pr;assets[key]={'method':metadata,'config':asdict(cfg)}
   print(split,key,reports[key],flush=True)
   (O/(split+'-progress.json')).write_text(json.dumps(reports))
 enc.verify();torch.save(arrays,O/(split+'.pt'))
 (O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),
   'reports':reports,'parameter_hash':digest(enc.model),'target_labels_in_inference':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
