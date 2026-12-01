from pathlib import Path
import sys,json,torch,copy
from build_public_method import build_public_method,parse_configuration
from stable_coarsening import StableCoarseningStudy
from coarsening_index import CoarseningStudy
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-coarsening-policy'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del classes
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];encoder=FrozenTextEncoder()
 settings=json.loads((O/'best_settings.json').read_text())[split];original=copy.deepcopy(settings['method']);settings['method']['coarsening_tolerance']=None;config=parse_configuration(settings['method'])
 base=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),encoder,settings['method'],settings['vocabulary']['mode'],settings['vocabulary']['partition_mode'])
 best=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),encoder,original,settings['vocabulary']['mode'],settings['vocabulary']['partition_mode']);study=StableCoarseningStudy(base,g,encoder,config,folds=config.coarsening_folds) if config.coarsening_folds>1 else CoarseningStudy(base,g,encoder,config,selection_metric=config.coarsening_metric);reports={};assets={};saved={'query_labels':ql,'gallery_labels':gl}
 tolerance=original['coarsening_tolerance']
 for policy in ['baseline','coarsest','closest','highest_score']:
  key=policy
  method,metadata=(best,{'mode':'baseline'}) if policy=='baseline' else study.build(tolerance,policy=policy)
  rows=torch.linspace(0,len(q)-1,32).long().cuda();score=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(score,single)
  assert torch.equal(method.score(q[rows.flip(0)]),score.flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  if policy=='baseline':
   ref=torch.load(P/'public-release-replay-v19'/(split+'.pt'),weights_only=True);assert torch.equal(ap,ref['ap']) and torch.equal(pr,ref['precision'])
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'changed_concepts':metadata.get('changed_concepts',0),'singleton_error':0.,'query_order_error':0.,'independence_queries':32,**check}
  assets[key]=metadata;saved[key+'_ap']=ap;saved[key+'_precision']=pr
  torch.save(saved,O/(split+'.pt'));(O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,key,reports[key],flush=True)
 encoder.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(encoder.model),'target_labels_in_inference':False,'query_independent':True},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)