"""Hold selected captions fixed and isolate deletion-difference normalization."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-counterfactual-magnitude-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')];os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from selection import select
from diagnostics import per_query_metrics
from ablation_protocol import protocol

def posterior(score):
 values,ids=score.topk(8,dim=-1)
 return torch.zeros_like(score).scatter_(1,ids,(100*values).softmax(-1)),ids

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 _,g,ql,gl,coverage=load_split(split)
 sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
 previous=torch.load(P/'caption-counterfactual-v1'/(split+'-evidence.pt'),weights_only=True)
 roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
 assert cache['paths']==sample['paths']==previous['paths']==roles['paths']
 q=cache['native'].cuda();unit_q=normalize(q.double(),dim=-1)
 construction=json.loads((O/'construction.json').read_text())
 assert hashlib.sha256((O/'magnitude-bank.pt').read_bytes()).hexdigest()==construction['bank_sha256']
 bank=torch.load(O/'magnitude-bank.pt',weights_only=True,map_location='cuda')
 parent,contexts=select(q,bank);assert torch.equal(contexts.cpu(),previous['contexts'])
 original=normalize(bank['original'].double(),dim=-1);removed=normalize(bank['removed'].double(),dim=-1)
 direct=[];identity_error=0.
 for batch,ids in zip(unit_q.split(32),contexts.split(32)):
  a=original[ids];b=removed[ids]
  score=(batch[:,None,:]*(a-b)).sum(-1)
  independent=(batch[:,None,:]*a).sum(-1)-(batch[:,None,:]*b).sum(-1)
  identity_error=max(identity_error,float((score-independent).abs().max()));direct.append(score)
 scores=dict(native_exact=unit_q@bank['source'].double().T,native_normalized=parent['native'],
   canonical_raw_delta=unit_q@(original[:601]-removed[:601]).T,
   selected_normalized_delta=parent['selected_erasure'],selected_raw_delta=torch.cat(direct))
 p0,ids0=posterior(scores['native_normalized']);pc,idsc=posterior(scores['canonical_raw_delta'])
 assert torch.equal(ids0,idsc)
 shift_error=float((p0-pc).abs().max());assert shift_error<1e-12 and identity_error<1e-12
 constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
 bridge=NativePosterior(constants,bank['source'],100.)
 metric=per_query_metrics();rows=[];saved={};native_output=bridge(q)
 errors=dict(dot_difference=identity_error,canonical_probability=shift_error)
 truth=roles['truth'];covered=truth>=0
 for name,score in scores.items():
  probabilities,ids=posterior(score);out=vector_query(bridge,q,probabilities)
  ap,pr,mk,pk=metric(out,g,ql[sample['indices']],gl,split)
  if name=='native_exact':
   errors['native_output']=float((out-native_output).abs().max());assert errors['native_output']<1e-6
   # The roles archive uses batch128 image features and a renormalized source.
   # It is not the exact reference for this batch32 native condition. Recovery
   # is checked against the parent experiment's identical normalized condition.
   direct_ap,direct_pr,_,_=metric(native_output,g,ql[sample['indices']],gl,split)
   errors['native_AP_direct']=float((ap-direct_ap).abs().max())
   assert errors['native_AP_direct']<1e-5
  if name=='native_normalized':
   errors['normalized_AP_replay']=float((ap.cpu()-previous['results']['native']['ap'].cpu()).abs().max())
   assert errors['normalized_AP_replay']<1e-5
  if name=='selected_normalized_delta':
   assert torch.equal(ids.cpu(),previous['ids']['selected_erasure'])
   errors['parent_AP_replay']=float((ap.cpu()-previous['results']['selected_erasure']['ap'].cpu()).abs().max())
   assert errors['parent_AP_replay']<1e-5
  if name=='selected_raw_delta':
   # Fixed-input checks use the actual output function without population statistics.
   small=vector_query(bridge,q[:11],probabilities[:11]);reverse=vector_query(bridge,q[:11].flip(0),probabilities[:11].flip(0)).flip(0)
   errors['batch']=float((small-out[:11]).abs().max());errors['order']=float((small-reverse).abs().max())
   assert errors['batch']<1e-6 and errors['order']<1e-6
  saved[name]=dict(ap=ap.cpu(),precision=pr.cpu(),ids=ids.cpu())
  difference=ap-saved['native_exact']['ap'].to(ap.device)
  row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
   delta_native=float(difference.mean()),paired_se=float(difference.std()/len(ap)**.5),
   top1_covered=float((ids.cpu()[covered,0]==truth[covered]).float().mean()),
   top8_covered=float((ids.cpu()[covered]==truth[covered,None]).any(-1).float().mean()))
  rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
 change=saved['selected_raw_delta']['ap']-saved['selected_normalized_delta']['ap']
 report=dict(split=split,queries=len(q),gallery=len(g),full_benchmark=False,inductive=True,diagnostic_only=True,
   results=rows,errors=errors,contexts_exact=True,raw_minus_normalized=dict(mean=float(change.mean()),paired_se=float(change.std()/len(change)**.5)),
   construction=construction,coverage=coverage,protocol=protocol(),seconds=time.time()-start)
 torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths']),O/(split+'-evidence.pt'))
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
