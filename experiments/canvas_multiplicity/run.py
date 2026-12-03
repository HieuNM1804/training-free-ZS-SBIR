"""Run the fixed canvas counting-measure intervention before loading labels."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'canvas-multiplicity-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from multiplicity_reader import CanvasMultiplicity


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def mean(x):return float(x.double().mean()) if x.numel() else None


@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 config=json.loads((B/'config.json').read_text());expected=config['clip_parameter_sha256']
 for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==config['assets'][name]
 cached_path=P/'layer-evidence-v1'/(split+'-sketch.pt');cached=torch.load(cached_path,weights_only=True,map_location='cpu')
 paths=cached['paths'];assert len(paths)==1024
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==expected;reader=CanvasMultiplicity(model);fixtures=reader.fixtures()
 features={};observations={};masks=[];errors={}
 for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
  values,stats,mask,checks=reader(pixels.cuda(),verify=batch==0)
  assert torch.equal(values['native'].cpu(),cached['native'][32*batch:32*batch+len(pixels)])
  for k,v in values.items():features.setdefault(k,[]).append(v.cpu())
  for k,v in stats.items():observations.setdefault(k,[]).append(v.cpu())
  masks.append(mask.cpu())
  for k,v in checks.items():errors[k]=max(errors.get(k,0.),v)
  if batch%8==0:print('BATCH',split,batch,round(time.time()-start,1),flush=True)
 assert digest(model)==expected and not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in model.parameters())
 del reader,model
 features={k:torch.cat(v) for k,v in features.items()};observations={k:torch.cat(v) for k,v in observations.items()};masks=torch.cat(masks)
 bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
 outputs={k:bridge(v.cuda()) for k,v in features.items()}
 selections={k:(normalize(v.cuda().double(),dim=-1)@bank['source'].double().T).topk(8,-1).indices.cpu() for k,v in features.items()}
 # Fixed outputs now exist. Evaluation labels and exact-name outcomes are first read here.
 _,g,ql,gl,coverage=load_split(split)
 sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True);assert sample['paths']==paths;ql=ql[sample['indices']]
 roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
 assert roles['paths']==paths and torch.equal(selections['native'],roles['ids'])
 truth=roles['truth'];covered=truth>=0;native_correct=selections['native'][:,0]==truth
 metric=per_query_metrics();rows=[];saved={};count=masks.sum(-1)
 for name,query in outputs.items():
  ap,pr,mk,pk=metric(query,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr,ids=selections[name])
  delta=ap-saved['native']['ap'];correct=selections[name][:,0]==truth
  row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,
   delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5),class_macro_delta=float(torch.stack([delta[ql==c].mean() for c in ql.unique()]).mean()),
   top1_covered=mean(correct[covered]),top8_covered=mean((selections[name][covered]==truth[covered,None]).any(-1)),
   corrected=int((correct&~native_correct&covered).sum()),broken=int((~correct&native_correct&covered).sum()))
  rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
 bins=[]
 for ix in torch.tensor_split(count.argsort(stable=True),4):
  bins.append(dict(queries=len(ix),min_count=int(count[ix].min()),max_count=int(count[ix].max()),mean_count=mean(count[ix]),
                   delta_primary=mean(saved['white_group']['ap'][ix]-saved['native']['ap'][ix])))
 observed={}
 for name,v in observations.items():
  observed[name]=dict(mean_per_layer_head=v.double().mean(0).tolist(),
   valid_duplicate_queries=int((count>1).sum()),mean_per_layer=count.new_tensor([]).tolist())
  valid=count>1
  observed[name]['mean_per_layer']=v[valid].double().mean((0,2)).tolist()
 raw_path=O/(split+'-raw.pt');torch.save(dict(features=features,observations=observations,masks=masks,paths=paths),raw_path)
 torch.save(dict(results=saved,indices=sample['indices'],paths=paths,white_count=count,white_masks=masks,
                 observations=observations,truth=truth),O/(split+'-evidence.pt'))
 report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
  primary_vs_shifted=mean(saved['white_group']['ap']-saved['shifted_group']['ap']),
  white_count=dict(mean=mean(count),min=int(count.min()),max=int(count.max()),no_duplicate_count=int((count<=1).sum())),
  observations=observed,observation_axes=['CLS_to_original_white_mass','original_white_key_pair_cosine','original_white_value_pair_cosine'],
  blank_count_quartiles=bins,errors=errors,fixtures=fixtures,native_cache_exact=True,parameter_sha256=expected,parameters_unchanged=True,
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
  input_hashes=dict(sketch_cache=sha(cached_path),constants=sha(B/'constants.pt'),text_bank=sha(B/'raw-text-bank.pt')),
  raw_remote=dict(path=str(raw_path),sha256=sha(raw_path),bytes=raw_path.stat().st_size),coverage=coverage,protocol=protocol(),
  training=False,gradients=False,augmentation=False,ensemble=False,inductive=True,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
