from pathlib import Path
import sys,json,time,torch
from dataclasses import replace
from public_method import PublicTextMethod,MethodConfiguration
import frozen_index
from functools import partial
from information_selection import information_order
ORIGINAL_COVERAGE=frozen_index.coverage_order
from public_vocabulary import prepare_vocabulary
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-information-selection'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];enc=FrozenTextEncoder();c=CONFIGS[split]
 if split=='sketchy_2':c=replace(c,hypotheses=4,query_prior=.5)
 if split=='sketchy_1':c=replace(c,source_prompt='a hand drawn sketch of a {}.',target_prompt='a picture of a {}.')
 config=MethodConfiguration(c,True,select_after_relation=split=='tuberlin',description_family={'sketchy_1':'shape','sketchy_2':'identity','tuberlin':'parts'}[split],relation_depth=3 if split=='sketchy_2' else 1,relation_style='called' if split=='sketchy_2' else 'parentheses')
 words,drawings,photos,vocab=prepare_vocabulary(enc,db['words'],db['bank'].cuda(),pb['bank'].cuda(),'identity' if split=='sketchy_2' else 'parent1',partition_mode='shortest' if split=='tuberlin' else 'identity')
 reports={};assets={};saved={'query_labels':ql,'gallery_labels':gl}
 for variant,epsilon in [('identity',None)]+[('temperature'+str(e),e) for e in [30.,70.,120.]]:
  frozen_index.coverage_order=ORIGINAL_COVERAGE if epsilon is None else partial(information_order,selection_scale=epsilon)
  method=PublicTextMethod(g,words,drawings,photos,enc,config)
  rows=torch.linspace(0,len(q)-1,32).long().cuda();scores=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(scores,single)
  assert torch.equal(method.score(q[rows.flip(0)]),scores.flip(0))
  ap,pr,checks=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  reports[variant]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'query_order_score_error':0.,'independence_queries':32,**checks}
  if variant=='identity':
   ref=torch.load(P/'public-release-replay-v8'/(split+'.pt'),weights_only=True)['ap'];delta=float((ap-ref).mean()*100);assert abs(delta)<.001
   reports[variant].update(reference_mAP_delta=delta,reference_ap_max_error=float((ap-ref).abs().max()))
  saved[variant+'_ap']=ap;saved[variant+'_precision']=pr;assets[variant]=method.metadata
  print(split,variant,reports[variant],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports));torch.save(saved,O/(split+'.pt'));del method;torch.cuda.empty_cache()
 enc.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'known_target_names':False,'query_independent':True,'vocabulary':vocab},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)