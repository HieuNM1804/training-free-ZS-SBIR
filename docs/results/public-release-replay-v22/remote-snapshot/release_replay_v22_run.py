from pathlib import Path
import sys,json,time,torch
from dataclasses import replace
from public_method import PublicTextMethod,MethodConfiguration
from build_public_method import build_public_method
from public_vocabulary import prepare_vocabulary
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-release-replay-v22'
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
 settings=json.loads((O/'best_settings.json').read_text())[split]
 start=time.time();method=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,settings['method'],settings['vocabulary']['mode'],settings['vocabulary']['partition_mode']);torch.cuda.synchronize();build=time.time()-start
 rows=torch.linspace(0,len(q)-1,64).long().cuda();scores=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(scores,single)
 assert torch.equal(method.score(q[rows.flip(0)]),scores.flip(0))
 ap,pr,checks=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
 key={'sketchy_1':'parent1_legacy_ap','sketchy_2':'identity_public_word_ap','tuberlin':'parent1_global_ap'}[split]
 reference=torch.load(P/'public-partition-control-v21'/(split+'.pt'),weights_only=True)[key]
 delta=float((ap-reference).mean()*100);assert torch.equal(ap,reference)
 timings={}
 for batch in [1,128]:
  for _ in range(3):method.score(q[:batch])
  torch.cuda.synchronize();start=time.perf_counter()
  for _ in range(20):method.score(q[:batch])
  torch.cuda.synchronize();timings[str(batch)]=(time.perf_counter()-start)*1000/20
 enc.verify();torch.save({'ap':ap,'precision':pr,'query_labels':ql,'gallery_labels':gl},O/(split+'.pt'))
 report={'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),'reference_mAP_delta':delta,'reference_ap_max_error':float((ap-reference).abs().max()),'singleton_score_error':0.,'query_order_score_error':0.,'independence_queries':64,'build_seconds':build,'scoring_ms_excluding_encoding_and_sort':timings,'parameter_hash':digest(enc.model),'metadata':method.metadata,**checks}
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));report.pop('metadata');print('REPLAY',report,flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)