from pathlib import Path
import sys,json,torch,hashlib
from dataclasses import replace
from public_method import PublicTextMethod,MethodConfiguration
from vocabulary_expansion import public_variants
from synonym_partition import partition_representatives
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-synonym-partition'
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
 variants={'chosen':db['words'] if split=='sketchy_2' else public_variants(db['words'])['parent1']};extra=sorted(set(w for words in variants.values() for w in words)-set(db['words']))
 all_words=db['words']+extra;lookup={w:i for i,w in enumerate(all_words)}
 drawing=db['bank'].cuda() if not extra else torch.cat([db['bank'].cuda(),enc.encode(['a drawing of a '+w+'.' for w in extra])])
 photo=pb['bank'].cuda() if not extra else torch.cat([pb['bank'].cuda(),enc.encode(['a photo of the '+w+'.' for w in extra])])
 (O/(split+'-vocabularies.json')).write_text(json.dumps(variants))
 family={'sketchy_1':'shape','sketchy_2':'identity','tuberlin':'parts'}[split]
 words=variants['chosen'];ids=torch.tensor([lookup[w] for w in words],device='cuda')
 original_words=words;drawing=drawing[ids];photo=photo[ids]
 for variant in ['identity','first','shortest','gallery']:
  selected,partition=partition_representatives(original_words,photo,g,variant)
  words=[original_words[i] for i in selected];ids=torch.tensor(selected,device='cuda')
  c=CONFIGS[split]
  if split=='sketchy_2':c=replace(c,hypotheses=4,query_prior=.5)
  config=MethodConfiguration(c,True,family,3 if split=='sketchy_2' else 1,'called' if split=='sketchy_2' else 'parentheses',split=='tuberlin')
  method=PublicTextMethod(g,words,drawing[ids],photo[ids],enc,config)
  rows=torch.linspace(0,len(q)-1,32).long().cuda();scores=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(scores,single)
  assert torch.equal(method.score(q[rows.flip(0)]),scores.flip(0))
  ap,pr,checks=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
  reports[variant]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'singleton_score_error':0.,'query_order_score_error':0.,'independence_queries':32,**checks}
  if variant=='identity':
   ref=torch.load(P/'public-release-replay-v5'/(split+'.pt'),weights_only=True)['ap'];delta=float((ap-ref).mean()*100);assert abs(delta)<.001
   reports[variant].update(reference_mAP_delta=delta,reference_ap_max_error=float((ap-ref).abs().max()))
  saved[variant+'_ap']=ap;saved[variant+'_precision']=pr;assets[variant]={'partition':partition,'method':method.metadata}
  print(split,variant,reports[variant],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports));torch.save(saved,O/(split+'.pt'));del method;torch.cuda.empty_cache()
 enc.verify();(O/(split+'-assets.json')).write_text(json.dumps(assets))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(enc.model),'known_target_names':False,'query_independent':True},indent=2))
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)