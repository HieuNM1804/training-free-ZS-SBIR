"""Evaluate the two-factor attention intervention with official retrieval metrics."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'cls-redistribution-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')];os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from ablation_protocol import protocol
from redistribution_reader import RedistributionReader

def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def correlation(a,b):
 a=a.double()-a.double().mean();b=b.double()-b.double().mean()
 return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30))

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 _,g,ql,gl,coverage=load_split(split)
 sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
 cached=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
 roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
 assert sample['paths']==cached['paths']==roles['paths'];paths=sample['paths']
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
 reader=RedistributionReader(model);features={};statistics={};errors={}
 for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
  outputs,stats,check=reader(pixels.cuda())
  assert torch.equal(outputs['native'].cpu(),cached['native'][32*batch:32*batch+len(pixels)])
  for k,v in outputs.items():features.setdefault(k,[]).append(v.cpu())
  for k,v in stats.items():statistics.setdefault(k,[]).append(v.cpu())
  for k,v in check.items():errors[k]=max(errors.get(k,0.),v)
  if batch%8==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
 reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
 features={k:torch.cat(v) for k,v in features.items()};statistics={k:torch.cat(v) for k,v in statistics.items()}
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 query=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
 outputs={k:query(v.cuda()) for k,v in features.items()}
 metric=per_query_metrics();truth=roles['truth'];covered=truth>=0;rows=[];saved={}
 for name,out in outputs.items():
  ap,pr,mk,pk=metric(out,g,ql[sample['indices']],gl,split)
  scores=normalize(features[name].cuda().double(),dim=-1)@bank['source'].double().T;ids=scores.topk(8,dim=-1).indices.cpu()
  saved[name]=dict(ap=ap.cpu(),precision=pr.cpu(),ids=ids)
  change=ap-saved['native']['ap'].to(ap.device)
  row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
    delta_native=float(change.mean()),paired_se=float(change.std()/len(ap)**.5),
    top1_covered=float((ids[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids[covered]==truth[covered,None]).any(-1).float().mean()))
  rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
 # Effects are descriptive paired AP differences; no data-dependent inference rule.
 effect={
  'self_removal_without_gain':saved['remove_self']['ap']-saved['native']['ap'],
  'gain_without_removal':saved['gain_only']['ap']-saved['native']['ap'],
  'gain_after_removal':saved['redistribute']['ap']-saved['remove_self']['ap'],
  'self_removal_after_gain':saved['redistribute']['ap']-saved['gain_only']['ap']}
 change=saved['redistribute']['ap']-saved['native']['ap'];labels=ql[sample['indices']].cpu()
 centered_change=change.clone()
 for c in labels.unique():centered_change[labels==c]-=centered_change[labels==c].mean()
 associations={}
 for key in ['ink_centroid','ink_extent']:
  x=statistics[key];centered=x.clone()
  for c in labels.unique():centered[labels==c]-=centered[labels==c].mean()
  associations[key]=dict(correlation=correlation(x,change),within_class_correlation=correlation(centered,centered_change))
 report=dict(split=split,queries=len(paths),gallery=len(g),full_benchmark=False,inductive=True,diagnostic_only=True,
   results=rows,factorial={k:dict(mean=float(v.mean()),paired_se=float(v.std()/len(v)**.5)) for k,v in effect.items()},
   spatial_associations=associations,mean_statistics={k:v.mean(0).tolist() for k,v in statistics.items()},
   errors=errors,parameter_sha256=expected,native_cache_exact=True,coverage=coverage,protocol=protocol(),seconds=time.time()-start,
   interpretation='Final patch-relative attention weights are identical under redistribution. Spatial associations alone do not establish center bias.')
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))
 torch.save(dict(results=saved,features=features,statistics=statistics,indices=sample['indices'],paths=paths),O/(split+'-evidence.pt'))
if __name__=='__main__':main(sys.argv[1])
