"""Full official evaluation of one fixed attention redistribution operation."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'cls-redistribution-full-v1'
sys.path[:0]=[str(B),str(P/'caption-counterfactual-source')];os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split,_retrieval_metrics
from predict import load_model
from native_posterior import NativePosterior
from ablation_protocol import protocol
from redistribution_reader import RedistributionReader

def digest(model):
 h=hashlib.sha256()
 for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

@torch.inference_mode()
def main(split):
 start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 q,g,ql,gl,coverage=load_split(split);official=protocol()
 root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 classes=json.loads((P/'sketchy/classes.json').read_text())[split];paths=[]
 for shard in range(4):
  names,_,_=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
  paths.extend(n for n in names if Path(n).parent.name in classes)
 assert len(paths)==len(q) and hashlib.sha256('\n'.join(paths).encode()).hexdigest()==coverage['sketch']['path_sha256']
 assert torch.equal(ql,torch.tensor([classes.index(Path(p).parent.name) for p in paths]))
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
 reader=RedistributionReader(model);encoded=[];native32=[];errors={};first=None
 for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
  pixels=pixels.cuda();values,_,checks=reader(pixels)
  if i==0:first=pixels.clone()
  encoded.append(values['redistribute'].cpu());native32.append(values['native'].cpu())
  for k,v in checks.items():errors[k]=max(errors.get(k,0.),v)
  if i%64==0:print('ENCODE',split,32*i,len(paths),round(time.time()-start,1),flush=True)
 changed=torch.cat(encoded).cuda();new_native=torch.cat(native32).cuda()
 errors['native_cache_max']=float((new_native-q).abs().max());assert errors['native_cache_max']<1e-5
 single=torch.cat([reader(p[None])[0]['redistribute'] for p in first[:5]])
 reversed_features=reader(first.flip(0))[0]['redistribute'].flip(0)
 errors['encoder_singleton']=float((single-changed[:5]).abs().max())
 errors['encoder_permutation']=float((reversed_features-changed[:len(first)]).abs().max())
 assert max(errors['encoder_singleton'],errors['encoder_permutation'])<1e-5
 reader.close();assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
 raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
 posterior=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
 output=posterior(changed)
 errors['query_singleton']=float((torch.cat([posterior(x[None]) for x in changed[:17]])-output[:17]).abs().max())
 errors['query_permutation']=float((posterior(changed[:17].flip(0)).flip(0)-output[:17]).abs().max())
 assert max(errors['query_singleton'],errors['query_permutation'])<1e-6
 reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
 ba,bp,mk,pk=_retrieval_metrics(load_model('cuda')(q),g,ql,gl,split)
 assert (len(q),len(g))==(reference['queries'],reference['gallery'])
 assert float(ba)==reference['mAP'] and float(bp)==reference['precision']
 na,np,_,_=_retrieval_metrics(posterior(q),g,ql,gl,split)
 expected_native={'sketchy_1':.6729541420936584,'sketchy_2':.6786208748817444,'tuberlin':.6771629452705383}[split]
 assert abs(float(na)-expected_native)<1e-6
 same_batch_native,_,_,_=_retrieval_metrics(posterior(new_native),g,ql,gl,split)
 assert abs(float(same_batch_native-na))<1e-5
 ap,pr,_,_=_retrieval_metrics(output,g,ql,gl,split)
 result=dict(split=split,queries=len(q),gallery=len(g),full_benchmark=True,official_evaluator=True,inductive=True,
   mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,baseline_mAP=float(ba),native_posterior_mAP=float(na),
   delta_native=float(ap-na),same_batch_native_mAP=float(same_batch_native),baseline_exact=True,
   native_reference_error=abs(float(na)-expected_native),errors=errors,coverage=coverage,protocol=official,parameter_sha256=expected,
   training=False,gradients=False,augmentation=False,ensemble=False,selection_uses_prior_unseen_diagnostics=True,seconds=time.time()-start)
 (O/(split+'.json')).write_text(json.dumps(result,indent=2));print('FULL_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main(sys.argv[1])
