from pathlib import Path
import sys,json,time,torch
from dataclasses import replace
from public_method import PublicTextMethod,MethodConfiguration
from build_public_method import build_public_method,parse_configuration

from public_vocabulary import prepare_vocabulary
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
from coverage_budget import coverage_curve
from coverage_knee import knee_size
P=Path('/kaggle/working/clip-rank');O=P/'public-knee-budget'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];enc=FrozenTextEncoder();c=CONFIGS[split]
 if split=='sketchy_2':c=replace(c,hypotheses=4,query_prior=.5)
 config=MethodConfiguration(c,True,select_after_relation=split=='tuberlin',description_family={'sketchy_1':'shape','sketchy_2':'identity','tuberlin':'parts'}[split],relation_depth=3 if split=='sketchy_2' else 1,relation_style='called' if split=='sketchy_2' else 'parentheses')
 settings=json.loads((O/'best_settings.json').read_text())[split];config=parse_configuration(settings['method'])
 words,drawings,photos,vocab=prepare_vocabulary(enc,db['words'],db['bank'].cuda(),pb['bank'].cuda(),settings['vocabulary']['mode'],settings['vocabulary']['partition_mode'])
 reports={};assets={};saved={'query_labels':ql,'gallery_labels':gl}
 curve,curve_metadata=coverage_curve(g,words,drawings,photos,config.retrieval,maximum=512)
 (O/(split+'-coverage.json')).write_text(json.dumps(curve_metadata))
 for threshold in [None,64,96,128,256,512]:
  variant='baseline' if threshold is None else 'horizon'+str(threshold)
  size,budget=(config.retrieval.size,{'control':True}) if threshold is None else knee_size(curve,threshold)
  setting=replace(config,retrieval=replace(config.retrieval,size=size,hypotheses=min(size,config.retrieval.hypotheses)))
  method=PublicTextMethod(g,words,drawings,photos,enc,setting)
  rows=torch.linspace(0,len(q)-1,32).long().cuda();scores=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(scores,single)
  assert torch.equal(method.score(q[rows.flip(0)]),scores.flip(0))
  ap,pr,checks=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  reports[variant]={'size':size,'coverage':curve[size-1],'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'query_order_score_error':0.,'independence_queries':32,**checks}
  if variant=='baseline':
   ref=torch.load(P/'public-release-replay-v16'/(split+'.pt'),weights_only=True)['ap'];delta=float((ap-ref).mean()*100);assert abs(delta)<.001
   reports[variant].update(reference_mAP_delta=delta,reference_ap_max_error=float((ap-ref).abs().max()))
  saved[variant+'_ap']=ap;saved[variant+'_precision']=pr;assets[variant]={'budget':budget,'method':method.metadata}
  print(split,variant,reports[variant],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports));torch.save(saved,O/(split+'.pt'));del method;torch.cuda.empty_cache()
 enc.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'known_target_names':False,'query_independent':True,'vocabulary':vocab},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)