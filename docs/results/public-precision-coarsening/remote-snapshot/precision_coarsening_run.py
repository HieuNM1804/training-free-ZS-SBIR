from pathlib import Path
import sys,json,torch,copy
from build_public_method import build_public_method,parse_configuration
from coarsening_index import CoarseningStudy
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-precision-coarsening'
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
 best=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),encoder,original,settings['vocabulary']['mode'],settings['vocabulary']['partition_mode']);study=CoarseningStudy(base,g,encoder,config,selection_metric='average_precision');reports={};assets={};saved={'query_labels':ql,'gallery_labels':gl}
 for tolerance in [None,0.,.005,.01,.02,.05]:
  key='baseline' if tolerance is None else 'tolerance'+str(tolerance)
  method,metadata=(best,{'mode':'baseline'}) if tolerance is None else study.build(tolerance)
  rows=torch.linspace(0,len(q)-1,32).long().cuda();score=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(score,single)
  assert torch.equal(method.score(q[rows.flip(0)]),score.flip(0))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  if tolerance is None:
   ref=torch.load(P/'public-release-replay-v17'/(split+'.pt'),weights_only=True);assert torch.equal(ap,ref['ap']) and torch.equal(pr,ref['precision'])
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'changed_concepts':metadata.get('changed_concepts',0),'singleton_error':0.,'query_order_error':0.,'independence_queries':32,**check}
  assets[key]=metadata;saved[key+'_ap']=ap;saved[key+'_precision']=pr
  torch.save(saved,O/(split+'.pt'));(O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,key,reports[key],flush=True)
 encoder.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(encoder.model),'target_labels_in_inference':False,'query_independent':True},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)