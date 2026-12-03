"""Compare context evidence and concept-deletion evidence with matched scoring."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-context-selection-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')];os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from ablation_protocol import protocol
from context_selection import select

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 _,g,ql,gl,coverage=load_split(split)
 sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
 old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
 roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
 previous=torch.load(P/'caption-counterfactual-v1'/(split+'-evidence.pt'),weights_only=True)
 parent=torch.load(P/'caption-counterfactual-magnitude-v1'/(split+'-evidence.pt'),weights_only=True)
 assert sample['paths']==old['paths']==roles['paths']==previous['paths']==parent['paths']
 construction=json.loads((P/'caption-counterfactual-magnitude-v1/construction.json').read_text())
 path=P/'caption-counterfactual-magnitude-v1/magnitude-bank.pt'
 assert hashlib.sha256(path.read_bytes()).hexdigest()==construction['bank_sha256']
 bank=torch.load(path,map_location='cuda',weights_only=True);q=old['native'].cuda()
 scores,contexts=select(q,bank);assert torch.equal(contexts['original'].cpu(),previous['contexts'])
 small,small_context=select(q[:17].flip(0),bank)
 selector_error=max(float((small[k].flip(0)-scores[k][:17]).abs().max()) for k in scores)
 assert selector_error<1e-12
 assert all(torch.equal(small_context[k].flip(0),contexts[k][:17]) for k in scores)
 unit_q=normalize(q.double(),dim=-1);source=bank['source']
 canonical=unit_q@(normalize(bank['original'][:601].double(),dim=-1)-normalize(bank['removed'][:601].double(),dim=-1)).T
 assert float((scores['delta']-canonical).min())>-1e-12
 all_scores={'native':unit_q@source.double().T,**{k+'_selected_delta':v for k,v in scores.items()}}
 bridge=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),source,100.)
 metric=per_query_metrics();rows=[];saved={};errors={'selector_batch_order':selector_error};truth=roles['truth'];covered=truth>=0
 for name,s in all_scores.items():
  values,ids=s.topk(8,dim=-1);probabilities=torch.zeros_like(s).scatter_(1,ids,(100*values).softmax(-1))
  output=vector_query(bridge,q,probabilities)
  ap,pr,mk,pk=metric(output,g,ql[sample['indices']],gl,split)
  if name=='original_selected_delta':
   errors['parent_AP']=float((ap.cpu()-parent['results']['selected_raw_delta']['ap']).abs().max());assert errors['parent_AP']<1e-5
   assert torch.equal(ids.cpu(),parent['results']['selected_raw_delta']['ids'])
  if name=='delta_selected_delta':
   errors['query_batch']=float((vector_query(bridge,q[:13],probabilities[:13])-output[:13]).abs().max())
   errors['query_order']=float((vector_query(bridge,q[:13].flip(0),probabilities[:13].flip(0)).flip(0)-output[:13]).abs().max())
   assert max(errors['query_batch'],errors['query_order'])<1e-6
  saved[name]=dict(ap=ap.cpu(),precision=pr.cpu(),ids=ids.cpu());diff=ap-saved['native']['ap'].to(ap.device)
  row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(diff.mean()),paired_se=float(diff.std()/len(q)**.5),
    top1_covered=float((ids.cpu()[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids.cpu()[covered]==truth[covered,None]).any(-1).float().mean()))
  rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
 agreement={k:float((v==contexts['original']).float().mean()) for k,v in contexts.items()}
 counts=torch.bincount(bank['owners'],minlength=601)
 report=dict(split=split,queries=len(q),gallery=len(g),full_benchmark=False,inductive=True,diagnostic_only=True,results=rows,
   errors=errors,original_context_exact=True,context_agreement=agreement,caption_counts=counts.tolist(),construction=construction,coverage=coverage,protocol=protocol(),seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))
 torch.save(dict(results=saved,contexts={k:v.cpu() for k,v in contexts.items()},paths=sample['paths'],indices=sample['indices']),O/(split+'-evidence.pt'))
if __name__=='__main__':main(sys.argv[1])
