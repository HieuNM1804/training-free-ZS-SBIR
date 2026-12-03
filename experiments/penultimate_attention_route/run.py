from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'penultimate-attention-route-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from analysis import posterior
from diagnostics import per_query_metrics
from reader import Reader
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 rolepath=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rolepath)==deps['concept_roles'][split]
 roles=torch.load(rolepath,map_location='cpu',weights_only=True)
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True);assert roles['paths']==cache['paths']
 for name in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model,bank['source']);parts={};obs={};checks={}
 for i,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=32,num_workers=2,shuffle=False)):
  pixels=pixels.cuda();features,observations,err=reader(pixels,verify=i==0)
  assert torch.equal(features['native'].cpu(),cache['native'][32*i:32*i+len(pixels)])
  if i==0:
   rev,_,_=reader(pixels.flip(0));one,_,_=reader(pixels[:1])
   err['order']=max(float((v-rev[k].flip(0)).abs().max()) for k,v in features.items())
   err['singleton']=max(float((v[:1]-one[k]).abs().max()) for k,v in features.items())
   assert err['order']<1e-5 and err['singleton']<1e-5,err
  for k,v in features.items():parts.setdefault(k,[]).append(v.cpu())
  for k,v in observations.items():obs.setdefault(k,[]).append(v.cpu())
  for k,v in err.items():checks[k]=max(checks.get(k,0.),v)
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 del model,reader
 features={k:torch.cat(v) for k,v in parts.items()};observations={k:torch.cat(v) for k,v in obs.items()}
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 original=cache['native'].cuda();queries={};selection={}
 for name,feature in features.items():
  dense,ids,weights=posterior(feature.cuda(),bank['source'])
  queries[name]=base(original) if name=='native' else vector_query(base,original,dense)
  selection[name]=dict(ids=ids.cpu(),weights=weights.cpu())
 _,g,ql,gl,_=load_split(split);labels=ql[roles['indices']];covered=roles['truth']>=0
 metric=per_query_metrics();results={};rows={}
 for name,query in queries.items():
  ap,pr,mk,pk=metric(query,g,labels,gl,split);results[name]=dict(ap=ap.cpu(),precision=pr.cpu())
  delta=results[name]['ap']-results['native']['ap'];ids=selection[name]['ids']
  macro=float(torch.stack([delta.double()[labels==c].mean() for c in labels.unique()]).mean())
  rows[name]=dict(mAP=float(ap.mean()),precision=float(pr.mean()),delta=float(delta.mean()),class_macro_delta=macro,
   top1=float((ids[covered,0]==roles['truth'][covered]).double().mean()),
   top8=float((ids[covered]==roles['truth'][covered,None]).any(-1).double().mean()),map_k=mk,p_k=pk)
  print('RESULT',split,name,json.dumps(rows[name]),flush=True)
 primary=rows['remove_values'];control=rows['remove_keys_values']
 gate=primary['delta']>0 and primary['class_macro_delta']>0 and primary['mAP']>control['mAP'] and primary['top8']>rows['native']['top8'] and primary['mAP']>rows['remove_bias']['mAP']
 torch.save(dict(results=results,selection=selection,observations=observations,labels=labels,truth=roles['truth'],
  indices=roles['indices'],paths=cache['paths']),O/(split+'-evidence.pt'))
 raw=O/(split+'-raw.pt');torch.save(dict(features=features,queries={k:v.cpu() for k,v in queries.items()}),raw)
 report=dict(id='penultimate-attention-route-v1',split=split,results=rows,gate_passed=gate,checks=checks,
  queries=len(original),gallery=len(g),parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
  raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
  full_benchmark=False,diagnostic_only=True,inductive=True,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
