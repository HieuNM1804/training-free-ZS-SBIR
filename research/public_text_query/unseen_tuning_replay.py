"""Original KD-SBIR evaluation of every candidate near the approximate maximum."""
from pathlib import Path
import json,time,torch
from original_data import load_split,_retrieval_metrics
from tuned_rotation_query import TunedRotationQuery
from run_manifest import capture
from unseen_tuning_search import rank
P=Path('/kaggle/working/clip-rank');O=P/'unseen-tuning-601-v3'

@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 constants=torch.load(P/'rotation-no-wordnet-full-v1/constants.pt',map_location='cuda',weights_only=True)
 rows=[json.loads(p.read_text()) for p in (O/'results').glob('*.json')];results=[];selection={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  q,g,ql,gl,coverage=load_split(split);source=capture(O,split,__file__)
  group=sorted([r for r in rows if r['split']==split],key=rank);checked={};margin=0.0002
  while True:
   candidates=[r for r in group if r in group[:3] or group[0]['mAP']-r['mAP']<=margin]
   pending=[r for r in candidates if r['id'] not in checked]
   if not pending:break
   for row in pending:
    query=TunedRotationQuery(constants,row['k'],row['beta'])(q)
    ap,pr,_,_=_retrieval_metrics(query,g,ql,gl,split)
    checked[row['id']]=dict(**{k:v for k,v in row.items() if k not in ['mAP','precision']},mAP=float(ap),precision=float(pr),search_mAP=row['mAP'],search_precision=row['precision'],original_evaluator=True)
    print('EXACT_CANDIDATE',split,row['k'],row['beta'],float(ap),flush=True)
   margin=max(margin,2*max(abs(v['mAP']-v['search_mAP']) for v in checked.values()))
  (O/(split+'-exact-candidates.json')).write_text(json.dumps(list(checked.values()),indent=2))
  best=min(checked.values(),key=rank);model=TunedRotationQuery(constants,best['k'],best['beta']);query=model(q)
  single=torch.cat([model(x[None]) for x in q[:17]])
  assert torch.allclose(query[:17],single,atol=1e-6,rtol=1e-6)
  assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
  result=dict(**best,official_replay_exact=True,query_batch_independent=True,query_order_independent=True,source_bundle_sha256=source,gallery_input_to_method=False,labels_input_to_method=False,frozen_clip=True,augmentation=False,prompt_ensemble=False,wordnet_used=False,sketch_residual_weight=0.0,transport_weight=0.1,zero_shot_claim=False,exact_candidate_count=len(checked),exact_candidate_margin=margin)
  (O/(split+'.json')).write_text(json.dumps(result,indent=2));results.append(result);selection[split]=result
  torch.save(dict(text_queries=query.cpu()),O/(split+'-queries.pt'))
 (O/'selection.json').write_text(json.dumps(selection,indent=2))
 (O/'comparison.json').write_text(json.dumps(dict(method='601 concepts, no residual; k and beta tuned on unseen',results=results,selection_uses_unseen_labels=True,strict_zero_shot=False,generalization_claim=False,published_sota_reproduction=None,search_plan=json.loads((O/'search-plan.json').read_text())),indent=2))
if __name__=='__main__':main()
