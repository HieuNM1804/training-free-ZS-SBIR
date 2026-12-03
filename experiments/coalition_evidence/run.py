"""Measure coherent source necessity before accessing semantic or AP outcomes."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'coalition-evidence-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')];os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from ablation_protocol import protocol
from coalition_reader import CoalitionReader

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def corr(a,b):
 a,b=a.double().flatten(),b.double().flatten();a,b=a-a.mean(),b-b.mean();den=a.norm()*b.norm()
 return float((a*b).sum()/den) if den>0 else None
def partial(a,b,z):
 xy,xz,yz=corr(a,b),corr(a,z),corr(b,z)
 if any(v is None for v in [xy,xz,yz]):return None
 den=(max(0.,1-xz*xz)*max(0.,1-yz*yz))**.5
 return (xy-xz*yz)/den if den>1e-10 else None
def auc(score,target):
 score,target=score.double().flatten(),target.bool().flatten();npos,nneg=int(target.sum()),int((~target).sum())
 if not npos or not nneg:return None
 order=score.argsort();_,counts=torch.unique_consecutive(score[order],return_counts=True);ends=counts.cumsum(0).double()
 ranks=torch.repeat_interleave(ends-(counts.double()-1)/2,counts)
 return float((ranks[target[order]].sum()-npos*(npos+1)/2)/(npos*nneg))
def mean(x):return float(x.double().mean()) if x.numel() else None

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 sample_path=P/'semantic-bottleneck-v1'/(split+'-ap.pt');sample=torch.load(sample_path,weights_only=True)
 cached_path=P/'layer-evidence-v1'/(split+'-sketch.pt');cached=torch.load(cached_path,weights_only=True)
 paths=sample['paths'];assert paths==cached['paths'] and len(paths)==1024
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');source=bank['source'].double()
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
 reader=CoalitionReader(model);native_scores=[];drops={};statistics={};errors={};iterations=[]
 white_score=normalize(reader.white_feature.double(),dim=-1)@source.T
 for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
  native,features,stats,check=reader(pixels.cuda(),verify=batch==0)
  assert torch.equal(native.cpu(),cached['native'][32*batch:32*batch+len(pixels)])
  score=normalize(native.double(),dim=-1)@source.T;native_scores.append(score.cpu())
  for name,value in features.items():
   ref=white_score if name.endswith('_white') else score
   change=ref[:,None]-normalize(value.double(),dim=-1)@source.T
   assert torch.isfinite(change).all();drops.setdefault(name,[]).append(change.float().cpu())
  for name,value in stats.items():
   if name=='iterations':iterations.append(value)
   else:statistics.setdefault(name,[]).append(value.cpu())
  for name,value in check.items():errors[name]=max(errors.get(name,0.),value)
  if batch%4==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
 reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
 assert not torch.is_grad_enabled();del reader,model,source,bank
 native_scores=torch.cat(native_scores);drops={k:torch.cat(v) for k,v in drops.items()};statistics={k:torch.cat(v) for k,v in statistics.items()}
 scores={'native':native_scores};all_signals={'native':native_scores}
 response_controls={}
 for family in ['coherent','permuted']:
  for label,change in [('raw',drops[family]),('white_subtracted',drops[family]-drops[family+'_white'])]:
   prefix=family+'_'+label
   all_signals[prefix+'_signed_sum']=change.sum(1);all_signals[prefix+'_positive_sum']=change.clamp_min(0).sum(1)
   all_signals[prefix+'_maximum']=change.max(1).values
   for suffix in ['signed_sum','maximum']:scores[prefix+'_'+suffix]=all_signals[prefix+'_'+suffix]
  response_controls[family]=dict(raw_white_correlation=corr(drops[family],drops[family+'_white']),
   mean_absolute_raw=mean(drops[family].abs()),mean_absolute_white=mean(drops[family+'_white'].abs()),
   mean_signed_raw=mean(drops[family]),mean_signed_white=mean(drops[family+'_white']))
 response_controls['coherent_permuted_correlation']=corr(drops['coherent'],drops['permuted'])
 ranked_ids={k:v.topk(8,dim=-1).indices for k,v in scores.items()}
 raw_path=O/(split+'-raw.pt');torch.save(dict(native_scores=native_scores,drops=drops,statistics=statistics,indices=sample['indices'],paths=paths),raw_path)
 # Label-free extraction and all declared rankings are now fixed.
 roles_path=P/'concept-roles-v1'/(split+'-evidence.pt');roles=torch.load(roles_path,weights_only=True,map_location='cpu')
 assert paths==roles['paths'] and torch.equal(sample['indices'],roles['indices'])
 ids,impact,truth=roles['ids'],roles['impact'],roles['truth'];covered=truth>=0;match=ids==truth[:,None]
 present=match.any(-1);lower=present&~match[:,0];non_tie=impact.abs()>1e-5
 signals={k:v.gather(1,ids) for k,v in all_signals.items()};posterior=(100*signals['native']).softmax(-1);signals['native_posterior']=posterior
 associations={}
 for name,value in signals.items():
  associations[name]=dict(utility_pearson=corr(value,impact),
   utility_within_query_pearson=corr(value-value.mean(-1,keepdim=True),impact-impact.mean(-1,keepdim=True)),
   utility_partial_posterior_pearson=partial(value,impact,posterior),
   utility_within_rank_pearson=[corr(value[:,j],impact[:,j]) for j in range(8)],
   utility_within_rank_partial_posterior=[partial(value[:,j],impact[:,j],posterior[:,j]) for j in range(8)],
   utility_positive_auc=auc(value[non_tie],impact[non_tie]>0),
   exact_name_argmax_within_top8=mean(match[present].gather(1,value[present].argmax(-1)[:,None])),
   exact_name_argmax_when_rank2_8=mean(match[lower].gather(1,value[lower].argmax(-1)[:,None])))
 recognition={}
 for name,top in ranked_ids.items():
  correct1=top[:,0]==truth;correct8=(top==truth[:,None]).any(-1)
  recognition[name]=dict(covered_count=int(covered.sum()),top1_covered=mean(correct1[covered]),top8_covered=mean(correct8[covered]),
   groups={k:dict(count=int(m.sum()),exact_top1=mean(correct1[m]),exact_top8=mean(correct8[m])) for k,m in sample['groups'].items() if k!='uncovered'})
 selected_drops={k:v.gather(2,ids[:,None,:].expand(-1,7,-1)) for k,v in drops.items()}
 report=dict(split=split,sampled_queries=len(paths),full_benchmark=False,diagnostic_only=True,inductive_observables=True,
  training=False,gradients=False,augmentation=False,ensemble=False,recognition=recognition,utility_associations=associations,
  response_controls=response_controls,errors=errors,native_cache_exact=True,parameter_sha256=expected,
  grouping=dict(k=7,empty_group_fraction=mean(statistics['count']==0),mean_sizes=statistics['count'].double().mean(0).tolist(),
   mean_ink_counts=statistics['ink_count'].double().mean(0).tolist(),max_lloyd_iterations=max(iterations)),
  native_top8_position_agreement_with_utility_archive=mean(ranked_ids['native']==ids),
  posterior_max_error_vs_utility_archive=float((posterior-roles['weights']).abs().max()),
  evidence_sources={str(p.relative_to(P)):sha(p) for p in [sample_path,cached_path,roles_path,B/'raw-text-bank.pt',B/'words.json']},
  remote_raw=dict(path=str(raw_path),sha256=sha(raw_path),bytes=raw_path.stat().st_size),
  protocol=protocol(),seconds=time.time()-start,
  interpretation='Within-image grouping and all-layer causal access removal, not attribution reproduction or an inference method. Partial correlations are descriptive diagnostic controls, not fitted scoring coefficients. No new retrieval metric is evaluated.')
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))
 torch.save(dict(paths=paths,indices=sample['indices'],utility_ids=ids,ranked_ids=ranked_ids,signals=signals,
  selected_drops=selected_drops,statistics=statistics,impact=impact,truth=truth),O/(split+'-evidence.pt'))
 print('RESULT',split,json.dumps({k:[v['top1_covered'],v['top8_covered']] for k,v in recognition.items()}),flush=True);print('COMPLETE',split,flush=True)
if __name__=='__main__':main(sys.argv[1])
