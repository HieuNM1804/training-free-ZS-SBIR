"""Extract all fixed neuron-path observables before reading diagnostic outcomes."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'neuron-support-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')];os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from ablation_protocol import protocol
from neuron_reader import NeuronSupport

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def corr(a,b):
 a,b=a.double().flatten(),b.double().flatten();a,b=a-a.mean(),b-b.mean();den=a.norm()*b.norm()
 return float((a*b).sum()/den) if den>0 else None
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
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
 reader=NeuronSupport(model,bank['source']);observables={};peak_ids=[];errors={};batch_checks={}
 for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
  pixels=pixels.cuda();native,values,peaks,check=reader(pixels)
  assert torch.equal(native.cpu(),cached['native'][32*batch:32*batch+len(pixels)])
  if batch==0:
   _,reverse,_,_=reader(pixels.flip(0))
   for name,value in values.items():
    error=float((value-reverse[name].flip(0)).abs().max());batch_checks[name]=error
    assert torch.allclose(value,reverse[name].flip(0),rtol=2e-5,atol=2e-6),(name,error)
  for name,value in values.items():
   assert torch.isfinite(value).all(),name
   observables.setdefault(name,[]).append(value.cpu())
  peak_ids.append(peaks.cpu())
  for name,value in check.items():errors[name]=max(errors.get(name,0.),value)
  if batch%8==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
 reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
 assert not torch.is_grad_enabled();del model,reader,bank
 observables={k:torch.cat(v) for k,v in observables.items()};peak_ids=torch.cat(peak_ids)
 rankings={k:observables[k] for k in ['native','path_sum','effective_positive_support']}
 rankings['negative_largest_fraction']=-observables['largest_fraction']
 rankings['native_minus_largest_positive']=observables['native']-observables['largest_positive']
 ranked_ids={k:v.topk(8,dim=-1).indices for k,v in rankings.items()}
 # All601 measurements and all rankings exist before loading truth or AP utility.
 raw_path=O/(split+'-raw.pt');torch.save(dict(observables=observables,peak_neurons=peak_ids,indices=sample['indices'],paths=paths),raw_path)
 roles_path=P/'concept-roles-v1'/(split+'-evidence.pt');roles=torch.load(roles_path,weights_only=True,map_location='cpu')
 assert paths==roles['paths'] and torch.equal(sample['indices'],roles['indices'])
 ids=roles['ids'];impact=roles['impact'];truth=roles['truth'];covered=truth>=0;match=ids==truth[:,None]
 present=match.any(-1);lower=present&~match[:,0];non_tie=impact.abs()>1e-5
 signals={k:v.gather(1,ids) for k,v in observables.items()}
 signals['native_posterior']=(100*signals['native']).softmax(-1)
 signals['archived_posterior']=roles['weights']
 signals['negative_largest_fraction']=-signals['largest_fraction']
 signals['native_minus_largest_positive']=signals['native']-signals['largest_positive']
 associations={}
 for name,value in signals.items():
  associations[name]=dict(utility_pearson=corr(value,impact),
   utility_within_query_pearson=corr(value-value.mean(-1,keepdim=True),impact-impact.mean(-1,keepdim=True)),
   utility_within_rank_pearson=[corr(value[:,j],impact[:,j]) for j in range(8)],
   utility_positive_auc=auc(value[non_tie],impact[non_tie]>0),
   exact_name_argmax_within_top8=mean(match[present].gather(1,value[present].argmax(-1)[:,None])),
   exact_name_argmax_when_rank2_8=mean(match[lower].gather(1,value[lower].argmax(-1)[:,None])))
 recognition={}
 for name,top in ranked_ids.items():
  correct1=top[:,0]==truth;correct8=(top==truth[:,None]).any(-1)
  recognition[name]=dict(covered_count=int(covered.sum()),top1_covered=mean(correct1[covered]),top8_covered=mean(correct8[covered]),
   groups={k:dict(count=int(m.sum()),exact_top1=mean(correct1[m]),exact_top8=mean(correct8[m])) for k,m in sample['groups'].items() if k!='uncovered'})
 summaries={k:dict(mean=mean(v),min=float(v.min()),max=float(v.max()),mean_by_rank=v.double().mean(0).tolist()) for k,v in signals.items()}
 report=dict(split=split,sampled_queries=len(paths),full_benchmark=False,diagnostic_only=True,inductive_observables=True,
  training=False,gradients=False,augmentation=False,ensemble=False,recognition=recognition,utility_associations=associations,
  signal_summary=summaries,errors=errors,order_errors=batch_checks,native_cache_exact=True,parameter_sha256=expected,
  native_top8_position_agreement_with_utility_archive=mean(ranked_ids['native']==ids),
  posterior_max_error_vs_utility_archive=float((signals['native_posterior']-roles['weights']).abs().max()),
  evidence_sources={str(p.relative_to(P)):sha(p) for p in [sample_path,cached_path,roles_path,B/'raw-text-bank.pt',B/'words.json']},
  remote_raw=dict(path=str(raw_path),sha256=sha(raw_path),bytes=raw_path.stat().st_size),
  protocol=protocol(),seconds=time.time()-start,
  interpretation='Frozen-routing path attribution only. No proof of neuron polysemanticity or finite causal influence. Exact names and archived AP utility are analysis outcomes only; no retrieval metric is newly evaluated.')
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))
 torch.save(dict(paths=paths,indices=sample['indices'],utility_ids=ids,ranked_ids=ranked_ids,signals=signals,
  peak_neurons_in_utility_top8=peak_ids.gather(1,ids),impact=impact,truth=truth),O/(split+'-evidence.pt'))
 print('RESULT',split,json.dumps(recognition),flush=True);print('COMPLETE',split,flush=True)
if __name__=='__main__':main(sys.argv[1])
