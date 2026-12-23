from pathlib import Path
import sys,json,copy,torch
from build_public_method import build_public_method,parse_configuration
from stable_coarsening import StableCoarseningStudy
from coarsening_index import CoarseningStudy
from equivalent_decoding import EquivalentDecoding
from lean_index import LeanPublicIndex
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-equivalent-decoding-v23'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();enc=FrozenTextEncoder()
 db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 setting=json.loads((O/'best_settings.json').read_text())[split];cfg=copy.deepcopy(setting['method'])
 tol=cfg['coarsening_tolerance'];template=cfg.get('source_rendering_prompt') or cfg['retrieval']['source_prompt']
 cfg['coarsening_tolerance']=None;cfg['source_rendering_prompt']=None
 config=parse_configuration(cfg)
 base=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,cfg,setting['vocabulary']['mode'],setting['vocabulary']['partition_mode'])
 if config.coarsening_folds>1:study=StableCoarseningStudy(base,g,enc,config,config.coarsening_folds,config.coarsening_partition)
 else:study=CoarseningStudy(base,g,enc,config,'average_precision')
 ref=P/'public-release-replay-v23';meta=json.loads((ref/(split+'.json')).read_text())['metadata']
 index=LeanPublicIndex.load(P/'public-lean-index-v23'/(split+'-index.pt'))
 reports={};saved={};assets={}
 for budget in [1,2,4,8]:
  method=EquivalentDecoding(index,study,meta['coarsening']['decisions'],enc,g,budget,tol,template)
  sample=q[:64];scores=method.score(sample)
  assert torch.equal(scores,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
  assert torch.equal(scores,method.score(sample.flip(0)).flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  if budget==1:assert torch.equal(ap,torch.load(ref/(split+'.pt'),weights_only=True)['ap'])
  key='budget'+str(budget);saved[key+'_ap']=ap;saved[key+'_precision']=pr;assets[key]=method.metadata
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_error':0.,'query_order_error':0.,**check}
  print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
 enc.verify();torch.save(saved,O/(split+'.pt'));(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'target_labels_in_inference':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
