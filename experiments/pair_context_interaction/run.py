from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
from PIL import Image
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'pair-context-interaction-v1';PRE=P/'pair-patch-context-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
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
 cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())[split]
 assert sha(PRE/(split+'-evidence.pt'))==deps['evidence'] and sha(PRE/(split+'-raw.pt'))==deps['raw']
 e=torch.load(PRE/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
 old=torch.load(PRE/(split+'-raw.pt'),map_location='cpu',weights_only=True)['all']
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True);assert e['paths']==cache['paths']
 paths,g=gallery_paths(split);pairs=e['pairs'];q=cache['native'].cuda()
 for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model)
 whitepath=O/(split+'-white.png');Image.new('RGB',(224,224),'white').save(whitepath)
 white=Images([str(whitepath)])[0].cuda()[None];white_native,wm=reader.context(white)
 ww,_=reader.run(white,wm,'all')
 def text_query(feature,original):
  dense,_,_=posterior(feature,bank['source']);return vector_query(base,original,dense)
 grand_query=text_query(ww,white_native)
 sketch_null=torch.empty_like(q,device='cpu');errors={}
 for batch,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=16,shuffle=False,num_workers=2)):
  lo=16*batch;hi=lo+len(pixels);memory={k:v.expand(-1,len(pixels),-1) for k,v in wm.items()}
  f,_=reader.run(pixels.cuda(),memory,'all');sketch_null[lo:hi]=text_query(f,q[lo:hi]).cpu()
 component={name:torch.zeros(1024,2,dtype=torch.float64) for name in ['joint','sketch_null','photo_null','grand']}
 for batch,(sk,photo,row,side) in enumerate(DataLoader(Pairs(cache['paths'],paths,pairs),batch_size=16,shuffle=False,num_workers=2)):
  sk=sk.cuda();photo=photo.cuda();_,memory=reader.context(photo)
  blank=white.expand(len(photo),-1,-1,-1);null_f,_=reader.run(blank,memory,'all')
  null_query=text_query(null_f,white_native.expand(len(photo),-1))
  joint_query=text_query(old[row,side].cuda(),q[row]);target=g[pairs[row,side]].cuda()
  entries=dict(joint=joint_query,sketch_null=sketch_null[row].cuda(),photo_null=null_query,grand=grand_query.expand(len(photo),-1))
  for name,query in entries.items():component[name][row,side]=cosine_similarity(query,target,dim=-1).double().cpu()
  if batch==0:
   actual,_=reader.run(sk,memory,'all');errors['joint_feature']=float((actual-old[row,side].cuda()).abs().max());assert errors['joint_feature']<1e-5
   _,single_memory=reader.context(photo[:1]);single,_=reader.run(white,single_memory,'all')
   errors['null_singleton']=float((single-null_f[:1]).abs().max());assert errors['null_singleton']<1e-5
  if batch%32==0:print('COUNTERFACTUALS',split,batch*16,2048,flush=True)
 reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
 errors['joint_score']=float((component['joint']-e['scores']['all']).abs().max());assert errors['joint_score']<1e-6
 scores=dict(native=e['scores']['native'],contextual=component['joint'],sketch_main=component['sketch_null']-component['grand'],
  photo_main=component['photo_null']-component['grand'],candidate_subtracted=component['joint']-component['photo_null'],
  interaction=component['joint']-component['sketch_null']-component['photo_null']+component['grand'])
 errors['identity']=float((scores['interaction']+scores['sketch_main']+scores['photo_main']+component['grand']-component['joint']).abs().max())
 assert errors['identity']<1e-12
 results={name:{group:summarize(value[mask],e['labels'][mask]) for group,mask in e['groups'].items()} for name,value in scores.items()}
 gate=(results['interaction']['all']['class_macro']>results['native']['all']['class_macro'] and results['interaction']['native_failure']['class_macro']>.5)
 torch.save(dict(components=component,scores=scores,labels=e['labels'],groups=e['groups'],pairs=pairs,paths=e['paths']),O/(split+'-evidence.pt'))
 report=dict(id='pair-context-interaction-v1',split=split,results=results,errors=errors,gate_passed=gate,dependencies=deps,
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
  parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,diagnostic_only=True,full_benchmark=False,
  training=False,gradients=False,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('RESULT',split,json.dumps(results),flush=True)

if __name__=='__main__':main(sys.argv[1])
