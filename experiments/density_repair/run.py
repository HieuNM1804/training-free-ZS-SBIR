from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'density-repair-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from photo_sampling import photo_sample
from analysis import posterior
from reader import Reader
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def append(rows,values):
 for k,v in values.items():
  if isinstance(v,dict):append(rows.setdefault(k,{}),v)
  else:rows.setdefault(k,[]).append(v.detach().cpu())
def join(rows):return {k:join(v) if isinstance(v,dict) else torch.cat(v) for k,v in rows.items()}

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text())
 for name in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
 rp=P/'concept-roles-v1'/(split+'-evidence.pt');deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 assert sha(rp)==deps['concept_roles'][split]
 roles=torch.load(rp,weights_only=True,map_location='cpu')
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu');assert cache['paths']==roles['paths']
 photo_paths,photo_native,photo_manifest=photo_sample(split)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model);domains={};checks={}
 for domain,paths,reference in [('sketch',cache['paths'],cache['native']),('photo',photo_paths,photo_native)]:
  stored={};errors={}
  for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
   pixels=pixels.cuda();features,observations,err=reader(pixels,verify=batch==0)
   discrepancy=float((features['native'].cpu()-reference[batch*32:batch*32+len(pixels)]).abs().max())
   assert discrepancy<1e-5
   if domain=='sketch':assert discrepancy==0.
   err['cache']=discrepancy
   if batch==0:
    reverse,_,_=reader(pixels.flip(0));single,_,_=reader(pixels[:1])
    err['order']=max(float((v-reverse[k].flip(0)).abs().max()) for k,v in features.items())
    err['singleton']=max(float((v[:1]-single[k]).abs().max()) for k,v in features.items())
    assert err['order']<1e-5 and err['singleton']<1e-5,err
   append(stored,dict(features=features,observations=observations))
   for k,v in err.items():errors[k]=max(errors.get(k,0.),v)
  domains[domain]=join(stored);domains[domain]['paths']=paths;checks[domain]=errors
  print('ENCODED',split,domain,len(paths),flush=True)
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 del model,reader
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
 original=cache['native'].cuda();queries={}
 for name,feature in domains['sketch']['features'].items():
  dense,_,_=posterior(feature.cuda(),bank['source'])
  queries[name]=base(original) if name=='native' else vector_query(base,original,dense)
 _,gallery,ql,gl,coverage=load_split(split);labels=ql[roles['indices']]
 metric=per_query_metrics();metrics={};rows={}
 for name,query in queries.items():
  ap,precision,mk,pk=metric(query,gallery,labels,gl,split);metrics[name]=dict(ap=ap.cpu(),precision=precision.cpu())
  delta=metrics[name]['ap']-metrics['native']['ap']
  macro=float(torch.stack([delta.double()[labels==c].mean() for c in labels.unique()]).mean())
  rows[name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),delta=float(delta.mean()),class_macro_delta=macro,map_k=mk,p_k=pk)
  print('RESULT',split,name,json.dumps(rows[name]),flush=True)
 words=json.loads((B/'words.json').read_text());canon=lambda x:re.sub('[^a-z0-9]','',x.lower())
 lookup={canon(w):i for i,w in enumerate(words)};recognition={};density_summary={}
 for domain,d in domains.items():
  truth=torch.tensor([lookup.get(canon(Path(p).parent.name),-1) for p in d['paths']]);covered=truth>=0
  recognition[domain]={}
  for name,feature in d['features'].items():
   _,ids,_=posterior(feature.cuda(),bank['source' if domain=='sketch' else 'target'])
   recognition[domain][name]=dict(covered=int(covered.sum()),top1=float((ids.cpu()[covered,0]==truth[covered]).double().mean()),
    top8=float((ids.cpu()[covered]==truth[covered,None]).any(-1).double().mean()))
  obs=d['observations'];density_summary[domain]={}
  for name,mask in obs['masks'].items():
   entry=dict(selected=int(mask.sum()),changed=int(obs['changed'][name].sum()),
    selected_attention_mass=float((obs['attention']*mask).sum(-1).double().mean()))
   for signal in ['darkness','ink','norms']:
    value=obs[signal].double();entry[signal]=dict(selected_mean=float(value[mask].mean()),other_mean=float(value[~mask].mean()))
   density_summary[domain][name]=entry
 primary=rows['published_density_repair'];control=rows['permuted_mask_repair']
 gate=primary['delta']>0 and primary['class_macro_delta']>0 and primary['mAP']>control['mAP']
 raw=O/(split+'-raw.pt');torch.save(dict(domains=domains,queries={k:v.cpu() for k,v in queries.items()}),raw)
 torch.save(dict(metrics=metrics,labels=labels,indices=roles['indices'],paths=cache['paths'],
  observations={k:d['observations'] for k,d in domains.items()}),O/(split+'-evidence.pt'))
 report=dict(id='density-repair-v1',split=split,queries=len(original),gallery=len(gallery),results=rows,gate_passed=gate,
  recognition=recognition,density=density_summary,checks=checks,photo_manifest=photo_manifest,
  raw_remote=dict(path=str(raw),bytes=raw.stat().st_size,sha256=sha(raw)),
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},parameter_sha256=cfg['clip_parameter_sha256'],
  parameters_unchanged=True,diagnostic_only=True,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
