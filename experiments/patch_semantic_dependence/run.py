from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'patch-semantic-dependence-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from native_posterior import NativePosterior
from analysis import posterior
from norm_data import gallery_paths
from reader import Reader
from data import Pairs,summarize
from dependence import scores,invariants
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 ref=P/'pair-patch-context-v1'/('reference-'+split+'.pt');assert sha(ref)==deps[split]
 e=torch.load(ref,weights_only=True,map_location='cpu')
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
 assert e['query_paths']==cache['paths'];paths,gallery=gallery_paths(split);pairs=e['pairs'];q=cache['native'].cuda()
 for asset in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/asset)==cfg['assets'][asset]
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
 _,ids,_=posterior(q,bank['source']);native_query=base(q)
 result_scores={'native':cosine_similarity(native_query[:,None],gallery[pairs].cuda(),dim=-1).double().cpu()}
 assert float((result_scores['native']-e['scores']['native_posterior']).abs().max())<1e-6
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model)
 profiles={role:torch.empty(1024,2,49,8,dtype=torch.float64) for role in ['sketch','photo']};errors={}
 loader=DataLoader(Pairs(cache['paths'],paths,pairs),batch_size=16,shuffle=False,num_workers=2)
 for batch,(qp,pp,row,side) in enumerate(loader):
  qnative,qlocal=reader(qp.cuda());pnative,plocal=reader(pp.cuda());selected=ids[row]
  err=max(float((qnative-q[row]).abs().max()),float((pnative.cpu()-gallery[pairs[row,side]]).abs().max()))
  assert err<1e-5;errors['native_features']=max(errors.get('native_features',0.),err)
  qs=torch.einsum('bjd,bcd->bjc',qlocal,bank['source'][selected]).double()
  ps=torch.einsum('bjd,bcd->bjc',plocal,bank['target'][selected]).double()
  profiles['sketch'][row,side]=qs.cpu();profiles['photo'][row,side]=ps.cpu()
  for name,value in scores(qs,ps).items():
   if name not in result_scores:result_scores[name]=torch.empty(1024,2,dtype=torch.float64)
   result_scores[name][row,side]=value.cpu()
  if batch==0:
   errors.update(invariants(qs,ps));_,reverse=reader(qp.flip(0).cuda());_,single=reader(qp[:1].cuda())
   errors['batch_order']=float((reverse.flip(0)-qlocal).abs().max())
   errors['singleton']=float((single-qlocal[:1]).abs().max())
   assert max(errors['batch_order'],errors['singleton'])<1e-5
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 labels=e['labels'];failed=result_scores['native'][:,0]<=result_scores['native'][:,1]+1e-7
 results={name:dict(all=summarize(value,labels),native_failed=summarize(value[failed],labels[failed])) for name,value in result_scores.items()}
 primary=results['dependence'];gate=all(primary['all']['class_macro']>results[c]['all']['class_macro'] for c in ['native','mean_profile','shuffled_dependence']) and primary['native_failed']['class_macro']>.5
 raw=O/(split+'-profiles.pt');torch.save(dict(profiles=profiles,ids=ids.cpu()),raw)
 torch.save(dict(scores=result_scores,labels=labels,pairs=pairs,paths=cache['paths'],failed=failed),O/(split+'-evidence.pt'))
 report=dict(id='patch-semantic-dependence-v1',split=split,results=results,gate_passed=gate,errors=errors,
  reference_sha256=sha(ref),raw=dict(sha256=sha(raw),bytes=raw.stat().st_size),parameter_sha256=cfg['clip_parameter_sha256'],
  parameters_unchanged=True,diagnostic_only=True,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,json.dumps(results),flush=True)

if __name__=='__main__':main(sys.argv[1])
