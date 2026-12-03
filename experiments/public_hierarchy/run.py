"""Measure public coarse-evidence reliability before proposing hierarchical retrieval."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'public-hierarchy-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from ablation_protocol import protocol

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return float(x.double().mean()) if x.numel() else None
def corr(a,b):
 a,b=a.double().flatten(),b.double().flatten();a,b=a-a.mean(),b-b.mean();den=a.norm()*b.norm()
 return float((a*b).sum()/den) if den>0 else None

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 structure_path=Path(__file__).parent/'structure.json';structure=json.loads(structure_path.read_text())
 words=json.loads((B/'words.json').read_text());assert words==structure['words'] and len(words)==601
 source_path=B/'raw-text-bank.pt';source=torch.load(source_path,weights_only=True,map_location='cuda')['source'].double()
 cached_path=P/'layer-evidence-v1'/(split+'-sketch.pt');cached=torch.load(cached_path,weights_only=True,map_location='cpu')
 q=normalize(cached['native'].cuda().double(),dim=-1);paths=cached['paths'];assert len(q)==1024
 roots=torch.tensor(structure['root_ids'],device='cuda');membership=torch.zeros(len(roots),601,dtype=torch.bool,device='cuda')
 for row,group in enumerate(structure['groups']):membership[row,group]=True
 assert membership.any(0).all();assert torch.equal(membership.sum(0).cpu(),torch.tensor(structure['membership_counts']))
 permutation=torch.randperm(len(roots),generator=torch.Generator().manual_seed(137)).cuda()
 def predict(features):
  score=normalize(features.double(),dim=-1)@source.T
  root_scores=score[:,roots];chosen=root_scores.argmax(-1);permit=membership[chosen];shuffled=membership[permutation[chosen]]
  return score,chosen,permit,shuffled
 score,chosen,permit,shuffled=predict(q)
 sampled=torch.arange(0,len(q),37,device='cuda');individual=[predict(q[i:i+1]) for i in sampled.tolist()]
 errors={'singleton_score':float((torch.cat([x[0] for x in individual])-score[sampled]).abs().max())}
 assert errors['singleton_score']<2e-14 and torch.equal(torch.cat([x[1] for x in individual]),chosen[sampled])
 assert torch.equal(predict(q.flip(0))[1].flip(0),chosen)
 errors['order_score']=float((predict(q.flip(0))[0].flip(0)-score).abs().max());assert errors['order_score']<2e-14
 scores={'native':score,'public_root_gated':score.masked_fill(~permit,-torch.inf),'shuffled_root_gated':score.masked_fill(~shuffled,-torch.inf)}
 selections={k:dict(ids=v.topk(8,-1).indices.cpu(),valid=v.topk(8,-1).values.isfinite().cpu()) for k,v in scores.items()}
 root_probability=(100*score[:,roots]).softmax(-1)
 compatible_probability=root_probability@membership.double()
 # No truth names, query groups or AP utility have entered predictions.
 roles_path=P/'concept-roles-v1'/(split+'-evidence.pt');roles=torch.load(roles_path,weights_only=True,map_location='cpu')
 assert roles['paths']==paths;ids,truth,impact=roles['ids'],roles['truth'],roles['impact'];covered=truth>=0
 assert torch.equal(selections['native']['ids'],ids)
 cpu_membership=membership.cpu();true_membership=cpu_membership[:,truth.clamp_min(0)].T&covered[:,None]
 oracle_allowed=(true_membership.int()@cpu_membership.int())>0
 oracle_scores=score.cpu().masked_fill(~oracle_allowed,-torch.inf)
 selections['true_root_oracle']=dict(ids=oracle_scores.topk(8,-1).indices,valid=oracle_scores.topk(8,-1).values.isfinite())
 native_correct=ids[:,0]==truth;predicted=chosen.cpu();permitted=permit.cpu();shuffle_permitted=shuffled.cpu()
 selected_compatible=permitted.gather(1,truth.clamp_min(0)[:,None]).squeeze(1)&covered
 truth_is_root=torch.isin(truth,roots.cpu());strict_descendant=covered&~truth_is_root
 recognition={};correct_vectors={}
 for name,selection in selections.items():
  correct1=(selection['ids'][:,0]==truth)&selection['valid'][:,0]
  correct8=((selection['ids']==truth[:,None])&selection['valid']).any(-1);correct_vectors[name]=correct1
  recognition[name]=dict(top1_covered=mean(correct1[covered]),top8_covered=mean(correct8[covered]),
   corrected_count=int((correct1&~native_correct&covered).sum()),broken_count=int((~correct1&native_correct&covered).sum()),
   strict_descendant_count=int(strict_descendant.sum()),top1_strict_descendant=mean(correct1[strict_descendant]),top8_strict_descendant=mean(correct8[strict_descendant]),
   truth_is_root_count=int((covered&truth_is_root).sum()),top1_truth_is_root=mean(correct1[covered&truth_is_root]))
 roots_of_prediction=cpu_membership[:,ids[:,0]].T
 same_root=(true_membership&roots_of_prediction).any(-1)
 coverage=dict(covered_count=int(covered.sum()),root_compatible_fraction=mean(selected_compatible[covered]),
  root_compatible_when_native_correct=mean(selected_compatible[covered&native_correct]),
  root_compatible_when_native_wrong=mean(selected_compatible[covered&~native_correct]),
  root_compatible_strict_descendant=mean(selected_compatible[strict_descendant]),
  native_wrong_shares_any_true_root_fraction=mean(same_root[covered&~native_correct]),
  mean_permitted_count=mean(permitted.sum(1)),mean_shuffled_permitted_count=mean(shuffle_permitted.sum(1)),
  mean_oracle_permitted_count=mean(oracle_allowed[covered].sum(1)),
  corrected_by_gating_despite_incompatible_root=int((correct_vectors['public_root_gated']&~selected_compatible&covered).sum()))
 assert coverage['corrected_by_gating_despite_incompatible_root']==0
 signals={'posterior':(100*score.gather(1,ids.cuda())).softmax(-1).cpu(),
  'root_compatible':permitted.gather(1,ids).double(),
  'compatible_root_probability':compatible_probability.gather(1,ids.cuda()).cpu(),
  'shuffled_root_compatible':shuffle_permitted.gather(1,ids).double()}
 associations={k:dict(utility_pearson=corr(v,impact),utility_within_query_pearson=corr(v-v.mean(-1,keepdim=True),impact-impact.mean(-1,keepdim=True)),
   utility_within_rank_pearson=[corr(v[:,j],impact[:,j]) for j in range(8)]) for k,v in signals.items()}
 report=dict(split=split,sampled_queries=len(q),diagnostic_only=True,full_benchmark=False,inductive_observables=True,
  recognition=recognition,coarse_evidence=coverage,associations=associations,errors=errors,structure=structure['metadata'],
  prior_native_top8_exact=True,source_sha256=sha(source_path),structure_sha256=sha(structure_path),
  cached_feature_sha256=sha(cached_path),utility_sha256=sha(roles_path),parameter_sha256=json.loads((B/'config.json').read_text())['clip_parameter_sha256'],
  encoder_executed=False,training=False,gradients=False,augmentation=False,ensemble=False,protocol=protocol(),seconds=time.time()-start,
  interpretation='Exact-name and privileged true-root outcomes only. Root-level public nodes can be fine classes themselves, so oracle scores are separated for strict descendants. No class labels or gallery statistics enter actual gated predictions.')
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))
 torch.save(dict(paths=paths,indices=roles['indices'],truth=truth,ids=ids,chosen_root_ids=roots[chosen].cpu(),
  selections=selections,signals=signals,true_membership=true_membership,root_ids=roots.cpu(),membership=cpu_membership,permutation=permutation.cpu(),impact=impact),O/(split+'-evidence.pt'))
 print('RESULT',split,json.dumps(recognition),flush=True);print('COARSE',split,json.dumps(coverage),flush=True)
if __name__=='__main__':main(sys.argv[1])
