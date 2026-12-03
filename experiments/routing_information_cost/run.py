from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'routing-information-cost-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from reader import Reader
from solver import solve
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())[split]
 previous=P/'reachability-specificity-v1'/(split+'-evidence.pt');assert sha(previous)==deps
 e=torch.load(previous,map_location='cpu',weights_only=True);mask=e['groups']['native_wrong'];indices=mask.nonzero().flatten()
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True);assert e['paths']==cache['paths']
 assert sha(B/'raw-text-bank.pt')==cfg['assets']['raw-text-bank.pt']
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model);parts={};checks={}
 for batch,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=32,num_workers=2,shuffle=False)):
  lo=32*batch;hi=lo+len(pixels);take=mask[lo:hi].nonzero().flatten();ix=take+lo
  candidates=torch.stack([e['truth'][ix],e['matched'][ix]],-1)
  directions=bank['source'][candidates].float()-bank['source'][e['values']['winner'][ix]][:,None].float()
  native,values,errors=reader.components(pixels.cuda(),directions,take.cuda())
  assert torch.equal(native.cpu(),cache['native'][lo:hi])
  for k,v in errors.items():checks[k]=max(checks.get(k,0.),v)
  if values is not None:
   for k,v in values.items():parts.setdefault(k,[]).append(v.cpu())
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 del model,reader
 data={k:torch.cat(v).cuda() for k,v in parts.items()};r=data['response'].flatten(0,1);c=data['constant'].flatten()
 lp=data['log_prior'][:,None].expand(-1,2,-1,-1).flatten(0,1)
 results={name:solve(r,c,prior) for name,prior in [('native',lp),('uniform',torch.zeros_like(lp))]}
 scaled=solve(3.7*r,3.7*c,lp)
 shift=torch.linspace(-.3,.3,12,device=r.device,dtype=torch.float64)[None,:,None]
 shifted=solve(r+shift,c-shift.sum(),lp)
 finite=torch.isfinite(results['native']['cost'])
 for name,other in [('scale',scaled),('shift',shifted)]:
  assert torch.equal(other['feasible'],results['native']['feasible'])
  checks[name]=float((other['cost'][finite]-results['native']['cost'][finite]).abs().max());assert checks[name]<1e-8
 expected=e['values']['bound'][indices,e['truth'][indices]].double().cuda()
 checks['prior_bound']=float((results['native']['maximum'].reshape(-1,2)[:,0]-expected).abs().max());assert checks['prior_bound']<2e-5
 labels=e['labels'][indices];summary={}
 for name,result in results.items():
  cost=result['cost'].reshape(-1,2).cpu();win=(cost[:,0]<cost[:,1]).double()+.5*(cost[:,0]==cost[:,1]).double()
  per_class=torch.stack([win[labels==k].mean() for k in labels.unique()])
  summary[name]=dict(count=len(cost),classes=len(per_class),true_win=float(win.mean()),class_macro_win=float(per_class.mean()),
   finite_by_direction=torch.isfinite(cost).sum(0).tolist(),zero_by_direction=(cost==0).sum(0).tolist(),
   median_finite_cost=[float(cost[:,j][torch.isfinite(cost[:,j])].median()) for j in range(2)],
   gap=float(result['gap'].abs().max()),residual=float(result['residual'].abs().max()),normalization=float(result['normalization'].max()))
 passed=summary['native']['class_macro_win']>.5 and summary['native']['class_macro_win']>summary['uniform']['class_macro_win']
 torch.save(dict(data={k:v.cpu() for k,v in data.items()},results={k:{n:t.cpu() for n,t in v.items()} for k,v in results.items()},indices=indices,labels=labels,
  truth=e['truth'][indices],matched=e['matched'][indices]),O/(split+'-evidence.pt'))
 report=dict(id='routing-information-cost-v1',split=split,summary=summary,gate_passed=passed,checks=checks,dependency_sha256=deps,
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},diagnostic_only=True,deployable=False,
  full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('RESULT',split,json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
