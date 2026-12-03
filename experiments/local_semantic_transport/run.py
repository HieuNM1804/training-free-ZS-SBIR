from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'local-semantic-transport-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from native_posterior import NativePosterior
from norm_data import gallery_paths
from reader import Reader
from data import Pairs,summarize
from transport import solve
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
 native_query=base(q);result_scores={'native':cosine_similarity(native_query[:,None],gallery[pairs].cuda(),dim=-1).double().cpu()}
 assert float((result_scores['native']-e['scores']['native_posterior']).abs().max())<1e-6
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model)
 permutation=torch.randperm(601,generator=torch.Generator().manual_seed(137)).cuda()
 raw=[];errors={};fixtures={}
 for name in ['transport','independent','permuted_transport']:result_scores[name]=torch.empty(1024,2,dtype=torch.float64)
 loader=DataLoader(Pairs(cache['paths'],paths,pairs),batch_size=16,shuffle=False,num_workers=2)
 for batch,(qp,pp,row,side) in enumerate(loader):
  qnative,qlocal,a=reader(qp.cuda());pnative,plocal,b=reader(pp.cuda())
  err=max(float((qnative-q[row]).abs().max()),float((pnative.cpu()-gallery[pairs[row,side]]).abs().max()))
  assert err<1e-5;errors['native_features']=max(errors.get('native_features',0.),err)
  qs=(100*(qlocal.double()@bank['source'].double().T)).softmax(-1).sqrt()
  ps=(100*(plocal.double()@bank['target'].double().T)).softmax(-1).sqrt()
  costs=(1-qs@ps.transpose(-1,-2)).clamp_min(0)
  permuted=(1-qs@ps[:,:,permutation].transpose(-1,-2)).clamp_min(0)
  if batch==0:
   fixtures=dict(sketch_root=qs[:2].cpu(),photo_root=ps[:2].cpu(),a=a[:2].cpu(),b=b[:2].cpu())
   _,reverse,_=reader(qp.flip(0).cuda());_,single,_=reader(qp[:1].cuda())
   errors['batch_order']=float((reverse.flip(0)-qlocal).abs().max());errors['singleton']=float((single-qlocal[:1]).abs().max())
   assert max(errors['batch_order'],errors['singleton'])<1e-5
  for j in range(len(row)):
   aa=a[j].cpu().numpy();bb=b[j].cpu().numpy();record=dict(row=int(row[j]),side=int(side[j]),a=aa,b=bb)
   for label,matrix in [('transport',costs[j]),('permuted_transport',permuted[j])]:
    matrix=matrix.cpu().numpy();score,independent,certificate,checks=solve(matrix,aa,bb)
    result_scores[label][row[j],side[j]]=score;record[label]=dict(cost=matrix,certificate=certificate)
    for key,value in checks.items():errors[key]=max(errors.get(key,0.),value)
    if label=='transport':result_scores['independent'][row[j],side[j]]=independent
   raw.append(record)
  if batch%16==0:print('PAIRS',split,(batch+1)*8,flush=True)
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 labels=e['labels'];failed=result_scores['native'][:,0]<=result_scores['native'][:,1]+1e-7
 results={name:dict(all=summarize(value,labels),native_failed=summarize(value[failed],labels[failed])) for name,value in result_scores.items()}
 primary=results['transport'];gate=all(primary['all']['class_macro']>results[c]['all']['class_macro'] for c in ['native','independent','permuted_transport']) and primary['native_failed']['class_macro']>.5
 rawpath=O/(split+'-raw.pt');torch.save(dict(records=raw,fixtures=fixtures),rawpath)
 torch.save(dict(scores=result_scores,labels=labels,pairs=pairs,paths=cache['paths'],failed=failed),O/(split+'-evidence.pt'))
 report=dict(id='local-semantic-transport-v1',split=split,results=results,gate_passed=gate,errors=errors,
  reference_sha256=sha(ref),raw=dict(sha256=sha(rawpath),bytes=rawpath.stat().st_size),parameter_sha256=cfg['clip_parameter_sha256'],
  parameters_unchanged=True,diagnostic_only=True,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,json.dumps(results),flush=True)

if __name__=='__main__':main(sys.argv[1])
