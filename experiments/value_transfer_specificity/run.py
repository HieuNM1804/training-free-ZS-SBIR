from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'value-transfer-specificity-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from analysis import posterior,grouped
from diagnostics import per_query_metrics
from donors import select
from value_reader import extract,transfer
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 deps=json.loads((Path(__file__).parent/'dependencies.json').read_text());cfg=json.loads((B/'config.json').read_text())
 def evidence(folder,expected):
  p=P/folder/(split+'-evidence.pt');assert sha(p)==expected
  return torch.load(p,map_location='cpu',weights_only=True)
 paired=evidence('paired-reference-semantics-v1',deps['paired'][split])
 sibling=evidence('sibling-state-interchange-v1',deps[split]['-evidence.pt'])
 reference=evidence('sibling-key-value-v1',deps['value_reference'][split])
 cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True)
 assert paired['paths']==cache['paths']
 donors,excluded=select(paired,sibling);selected=donors.flatten().unique(sorted=True)
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 assert digest(model)==cfg['clip_parameter_sha256'];states=extract(model,cache,selected)
 lookup={int(j):i for i,j in enumerate(selected)}
 positions=torch.tensor([[lookup[int(j)] for j in row] for row in donors]);features={};errors={}
 for column,name in enumerate(['native','same_source','same_class','cross_class']):
  parts=[]
  for lo in range(0,len(donors),16):
   ix=positions[lo:lo+16];parts.append(transfer(model.visual,states[:,ix[:,0]].cuda(),states[:,ix[:,column]].cuda()).cpu())
  features[name]=torch.cat(parts)
 oldrows={int(row[2]):i for i,row in enumerate(sibling['pairs'])}
 take=torch.tensor([oldrows[int(j)] for j in donors[:,0]])
 for name,old in [('native','0'),('same_source','2')]:
  target=reference['features'][old][take];errors[name]=float((features[name]-target).abs().max());assert errors[name]<1e-5
  features[name]=target
 assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters());del model
 for asset in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/asset)==cfg['assets'][asset]
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 _,gallery,all_labels,gl,_=load_split(split);bad=donors[:,0]
 labels=paired['labels'][bad];truth=paired['truth'][bad]
 assert torch.equal(labels,all_labels[paired['indices'][bad]])
 rivals=paired['selection']['native_dense_replay']['ids'][bad,0]
 cross_truth=paired['truth'][donors[:,3]];original=cache['native'][bad].cuda()
 exclusions=[paired['paired'][row].unique(sorted=True) for row in donors]
 results={};queries={};selection={};rows={};evaluate=per_query_metrics()
 for name,feature in features.items():
  dense,ids,_=posterior(feature.cuda(),bank['source'])
  query=vector_query(base,original,dense);queries[name]=query.cpu();selection[name]=ids.cpu();aps=[];prs=[]
  for i,excluded_photos in enumerate(exclusions):
   keep=torch.ones(len(gallery),dtype=torch.bool);keep[excluded_photos]=False
   ap,precision,_,_=evaluate(query[i:i+1],gallery[keep.cuda()],labels[i:i+1],gl[keep],split)
   aps.append(ap.cpu());prs.append(precision.cpu())
  ap=torch.cat(aps);precision=torch.cat(prs);ids=ids.cpu()
  logits=feature.double()@bank['source'].cpu().double().T
  ix=torch.arange(len(donors));original_margin=logits[ix,truth]-logits[ix,rivals]
  donor_margin=logits[ix,cross_truth]-logits[ix,truth]
  results[name]=dict(ap=ap,precision=precision,original_margin=original_margin,donor_margin=donor_margin)
  rows[name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),original_top1=float((ids[:,0]==truth).double().mean()),
   original_top8=float((ids==truth[:,None]).any(1).double().mean()),cross_donor_top1=float((ids[:,0]==cross_truth).double().mean()),
   original_margin=grouped(original_margin,labels,paired['paired'][bad],torch.ones(len(bad),dtype=torch.bool)),
   donor_margin=grouped(donor_margin,labels,paired['paired'][bad],torch.ones(len(bad),dtype=torch.bool)))
  print('RESULT',split,name,json.dumps(rows[name]),flush=True)
 torch.save(dict(states=states,selected=selected,donors=donors,positions=positions,exclusions=exclusions,features=features,queries=queries,
  results=results,selection=selection,labels=labels,truth=truth,rivals=rivals,cross_truth=cross_truth,original=original.cpu()),O/(split+'-evidence.pt'))
 report=dict(id='value-transfer-specificity-v1',split=split,pairs=len(donors),excluded_pairs=excluded,results=rows,errors=errors,
  training=False,gradients=False,deployable=False,full_benchmark=False,diagnostic_only=True,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
