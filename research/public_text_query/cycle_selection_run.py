from pathlib import Path
import sys,json,torch
from dataclasses import replace
from public_method import PublicTextMethod,MethodConfiguration
from best_index import PublicRetrieval
from cycle_selection import CycleSelectedRetrieval
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-cycle-selection'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];enc=FrozenTextEncoder();c=CONFIGS[split]
 if split=='sketchy_2':c=replace(c,hypotheses=4,query_prior=.5)
 reports={};assets={};saved={'query_labels':ql,'gallery_labels':gl}
 family={'sketchy_1':'shape','sketchy_2':'identity','tuberlin':'parts'}[split]
 for variant in ['baseline','cycle_identity','cycle_aliases']:
  config=MethodConfiguration(c,split!='tuberlin',family,3 if split=='sketchy_2' else 1,'called' if split=='sketchy_2' else 'parentheses')
  method=PublicTextMethod(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,config)
  if variant!='baseline':
   base=PublicRetrieval(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,c)
   method=CycleSelectedRetrieval(base,g,enc,c,config.relation_depth,config.relation_style,family,variant.split('_')[1])
  rows=torch.linspace(0,len(q)-1,32).long().cuda();scores=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(scores,single)
  assert torch.equal(method.score(q[rows.flip(0)]),scores.flip(0))
  ap,pr,checks=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  reports[variant]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'query_order_score_error':0.,'independence_queries':32,**checks}
  if variant=='baseline':
   ref=torch.load(P/'public-release-replay-v3'/(split+'.pt'),weights_only=True)['ap'];delta=float((ap-ref).mean()*100);assert abs(delta)<.001
   reports[variant].update(reference_mAP_delta=delta,reference_ap_max_error=float((ap-ref).abs().max()))
  saved[variant+'_ap']=ap;saved[variant+'_precision']=pr;assets[variant]=method.metadata
  print(split,variant,reports[variant],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports));torch.save(saved,O/(split+'.pt'));del method;torch.cuda.empty_cache()
 enc.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'known_target_names':False,'query_independent':True},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)