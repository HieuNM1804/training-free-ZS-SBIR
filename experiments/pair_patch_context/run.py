from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'pair-patch-context-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from native_posterior import NativePosterior
from vector_query import vector_query
from analysis import posterior
from norm_data import gallery_paths
from reader import Reader
from data import Pairs,summarize
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 ref=O/('reference-'+split+'.pt');assert sha(ref)==deps[split]
 e=torch.load(ref,weights_only=True,map_location='cpu')
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
 roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
 assert e['query_paths']==cache['paths']==roles['paths']
 paths,g=gallery_paths(split);pairs=e['pairs'];q=cache['native'].cuda()
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model)
 native_query=base(q);scores={'native':cosine_similarity(native_query[:,None],g[pairs].cuda(),dim=-1).double().cpu()}
 scores.update({k:torch.zeros_like(scores['native']) for k in ['all','final']})
 assert float((scores['native']-e['scores']['native_posterior']).abs().max())<1e-6
 selections={k:torch.zeros(1024,2,8,dtype=torch.long) for k in ['all','final']};features={k:torch.empty(1024,2,512) for k in ['all','final']}
 errors={};mass_rows=torch.empty(1024,2,12)
 loader=DataLoader(Pairs(cache['paths'],paths,pairs),batch_size=16,shuffle=False,num_workers=2)
 for batch,(sk,photo,row,side) in enumerate(loader):
  sk=sk.cuda();photo=photo.cuda();p_native,memory=reader.context(photo)
  err=float((p_native.cpu()-g[pairs[row,side]]).abs().max());assert err<1e-5
  errors['photo_cache']=max(errors.get('photo_cache',0.),err)
  for mode in ['all','final']:
   f,mass=reader.run(sk,memory,mode)
   if mode=='final':
    delta=float((f-q[row]).abs().max());assert delta<1e-5
    errors['final_cache']=max(errors.get('final_cache',0.),delta);f=q[row]
   dense,ids,_=posterior(f,bank['source'])
   query=vector_query(base,q[row],dense)
   if mode=='final':query=native_query[row]
   scores[mode][row,side]=cosine_similarity(query,g[pairs[row,side]].cuda(),dim=-1).double().cpu()
   selections[mode][row,side]=ids.cpu();features[mode][row,side]=f.cpu()
   if mode=='all':mass_rows[row,side]=mass.cpu()
  if batch==0:
   n,_=reader.run(sk,memory,'none');dup,_=reader.run(sk,memory,'self_duplicate')
   direct= torch.nn.functional.normalize(model.encode_image(sk).float(),dim=-1)
   _,single_memory=reader.context(photo[:1]);single,_=reader.run(sk[:1],single_memory,'all')
   _,rev_memory=reader.context(photo.flip(0));reverse,_=reader.run(sk.flip(0),rev_memory,'all')
   errors.update(manual=float((n-direct).abs().max()),duplicate=float((n-dup).abs().max()),
    final=float((n-features['final'][row,side].cuda()).abs().max()),
    singleton=float((single-features['all'][row[:1],side[:1]].cuda()).abs().max()),
    order=float((reverse.flip(0)-features['all'][row,side].cuda()).abs().max()))
   assert max(errors.values())<1e-5,errors
  if batch%32==0:print('PAIRS',split,batch*16,2048,flush=True)
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 del model,reader
 labels=e['labels'];failure=e['groups']['native_failure'];groups=dict(all=torch.ones(1024,dtype=torch.bool),native_failure=failure)
 result={name:{group:summarize(value[mask],labels[mask]) for group,mask in groups.items()} for name,value in scores.items()}
 words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
 truth=roles['truth'];negative_truth=torch.tensor([lookup.get(canon(Path(paths[int(j)]).parent.name),-1) for j in pairs[:,1]])
 covered=truth>=0;negative_covered=negative_truth>=0;recognition={}
 for mode in ['all','final']:
  ids=selections[mode]
  recognition[mode]=dict(positive_top8=float((ids[covered,0]==truth[covered,None]).any(-1).double().mean()),
   negative_adoption=float((ids[negative_covered,1,0]==negative_truth[negative_covered]).double().mean()))
 gate=(result['all']['all']['class_macro']>result['native']['all']['class_macro'] and
  result['all']['native_failure']['class_macro']>.5 and recognition['all']['positive_top8']>recognition['final']['positive_top8'] and
  recognition['all']['negative_adoption']<=recognition['final']['negative_adoption'])
 raw=O/(split+'-raw.pt');torch.save(features,raw)
 torch.save(dict(scores=scores,selections=selections,labels=labels,pairs=pairs,groups=groups,truth=truth,
  negative_truth=negative_truth,context_mass=mass_rows,paths=cache['paths']),O/(split+'-evidence.pt'))
 report=dict(id='pair-patch-context-v1',split=split,results=result,recognition=recognition,gate_passed=gate,errors=errors,
  raw_remote=dict(path=str(raw),bytes=raw.stat().st_size,sha256=sha(raw)),dependency_sha256=deps[split],
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
  diagnostic_only=True,full_benchmark=False,inductive_pair_score=True,training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('RESULT',split,json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
