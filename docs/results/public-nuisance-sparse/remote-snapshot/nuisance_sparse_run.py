from pathlib import Path
import sys,json,time,torch
from dataclasses import replace
from public_method import PublicTextMethod,MethodConfiguration
from build_public_method import build_public_method,parse_configuration
from sparse_text_index import SparseTextRetrieval
from nuisance_sparse import NuisanceSparseRetrieval,public_depiction_basis
from public_vocabulary import prepare_vocabulary
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-nuisance-sparse'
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
 base=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,settings['method'],settings['vocabulary']['mode'],settings['vocabulary']['partition_mode'])
 vocab=base.metadata['vocabulary_preparation'];reports={};assets={};saved={'query_labels':ql,'gallery_labels':gl}
 basis,spectrum=public_depiction_basis(db['bank'].cuda(),pb['bank'].cuda())
 torch.save({'basis':basis.cpu(),'spectrum':spectrum.cpu()},O/(split+'-basis.pt'))
 for rank in [None,0,1,4,16,64]:
  variant='baseline' if rank is None else 'rank'+str(rank)
  method=base if rank is None else NuisanceSparseRetrieval(base,g,basis,rank,.225)
  if rank is not None:
   projected=method.project(q);solver_checks=dict(method.last_checks)
   if rank==0:
    control=SparseTextRetrieval(base,g,.225,'raw',calibrate=True)
    assert torch.equal(control.project(q[:16]),projected[:16]);del control
  rows=torch.linspace(0,len(q)-1,16).long().cuda();scores=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(scores,single)
  assert torch.equal(method.score(q[rows.flip(0)]),scores.flip(0))
  if rank is not None:assert torch.equal(scores,method.score_cached(q[rows],projected[rows]))
  ap,pr,checks=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics) if rank is None else evaluate(torch.arange(len(q),device='cuda'),g,ql,gl,split,lambda a,b:method.score_cached(q[a],projected[a]),data._retrieval_metrics)
  reports[variant]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'query_order_score_error':0.,'independence_queries':16,**checks}
  if variant=='baseline':
   ref=torch.load(P/'public-release-replay-v15'/(split+'.pt'),weights_only=True)['ap'];delta=float((ap-ref).mean()*100);assert abs(delta)<.001
   reports[variant].update(reference_mAP_delta=delta,reference_ap_max_error=float((ap-ref).abs().max()))
  if rank is not None:reports[variant]['solver_checks']=solver_checks
  saved[variant+'_ap']=ap;saved[variant+'_precision']=pr;assets[variant]=method.metadata
  print(split,variant,reports[variant],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports));torch.save(saved,O/(split+'.pt'));del method;torch.cuda.empty_cache()
 enc.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'known_target_names':False,'query_independent':True,'vocabulary':vocab},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)