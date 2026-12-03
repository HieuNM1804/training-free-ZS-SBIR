from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
from torch.nn.functional import normalize,cosine_similarity
P=Path('/kaggle/working/clip-rank');O=P/'pair-patch-context-v1';B=P/'baseline-k8-sum-branch/package'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
 source=Path(status['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
 from native_posterior import NativePosterior
 from vector_query import vector_query
 from norm_data import gallery_paths
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 reports={};checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  report=json.loads((O/(split+'.json')).read_text());reports[split]=report
  for name,h in report['source_sha256'].items():assert sha(source/name)==h
  rp=Path(report['raw_remote']['path']);assert sha(rp)==report['raw_remote']['sha256']
  raw=torch.load(rp,map_location='cpu',weights_only=True);e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
  cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True)
  _,gallery=gallery_paths(split);q=cache['native'].cuda();pairs=e['pairs'];errors={}
  native=cosine_similarity(base(q)[:,None],gallery[pairs].cuda(),dim=-1).double().cpu()
  errors['native']=float((native-e['scores']['native']).abs().max())
  for mode in ['all','final']:
   feature=raw[mode].reshape(-1,512).cuda();original=q[:,None].expand(-1,2,-1).reshape(-1,512)
   values,ids=(normalize(feature.double(),dim=-1)@bank['source'].double().T).topk(8,-1)
   dense=torch.zeros(len(feature),601,device='cuda',dtype=torch.float64).scatter_(1,ids,(100*values).softmax(-1))
   query=vector_query(base,original,dense)
   if mode=='final':query=base(q)[:,None].expand(-1,2,-1).reshape(-1,512)
   score=cosine_similarity(query,gallery[pairs.flatten()].cuda(),dim=-1).reshape(-1,2).double().cpu()
   assert torch.equal(ids.cpu().reshape(-1,2,8),e['selections'][mode])
   errors[mode]=float((score-e['scores'][mode]).abs().max())
  assert max(errors.values())<1e-6,errors
  errors['final_control_roundoff']=float((e['scores']['native']-e['scores']['final']).abs().max())
  assert errors['final_control_roundoff']<2e-7
  def decisions(s):
   margin=s[:,0]-s[:,1]
   return (margin>1e-7).double()+.5*(margin.abs()<=1e-7).double()
  assert torch.equal(decisions(e['scores']['native']),decisions(e['scores']['final']))
  for mode,scores in e['scores'].items():
   margins=scores[:,0]-scores[:,1]
   success=(margins>1e-7).double()+.5*(margins.abs()<=1e-7).double()
   for group,mask in e['groups'].items():
    labels=e['labels'][mask];selected=success[mask]
    macro=float(torch.stack([selected[labels==c].mean() for c in labels.unique()]).mean())
    row=report['results'][mode][group]
    assert abs(macro-row['class_macro'])<1e-12 and abs(float(selected.mean())-row['success'])<1e-12
  for mode in ['all','final']:
   truth=e['truth'];negative=e['negative_truth'];covered=truth>=0;nc=negative>=0;ids=e['selections'][mode]
   top8=float((ids[covered,0]==truth[covered,None]).any(-1).double().mean())
   adoption=float((ids[nc,1,0]==negative[nc]).double().mean())
   assert top8==report['recognition'][mode]['positive_top8'] and adoption==report['recognition'][mode]['negative_adoption']
  checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
 summary=dict(id='pair-patch-context-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,gate_passed=all(r['gate_passed'] for r in reports.values()),
  diagnostic_only=True,full_benchmark=False,inductive_pair_score=True,
  limits='Labels selected diagnostic hard pairs. Every pair score uses one sketch and one photo with fixed public text; no population statistics. Pair accuracy is not retrieval mAP. Candidate-conditioned concept adoption must not be mistaken for improved sketch recognition.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
