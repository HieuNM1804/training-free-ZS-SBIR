from pathlib import Path
import hashlib,json,os,sys,zipfile
import numpy as np
import torch
from sklearn.neighbors import LocalOutlierFactor
P=Path('/kaggle/working/clip-rank');O=P/'density-repair-v1';B=P/'baseline-k8-sum-branch/package'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
 source=Path(status['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
 from original_data import load_split
 from native_posterior import NativePosterior
 from diagnostics import per_query_metrics
 bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
 base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
 reports={};checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  r=json.loads((O/(split+'.json')).read_text());reports[split]=r
  for name,h in r['source_sha256'].items():assert sha(source/name)==h
  path=Path(r['raw_remote']['path']);assert sha(path)==r['raw_remote']['sha256']
  raw=torch.load(path,map_location='cpu',weights_only=True);e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True);errors={}
  for domain,obs in e['observations'].items():
   fixture=obs['patch_fixture'][0]
   dist=torch.norm(fixture[:,None]-fixture[None,:],dim=-1,p=2).square().numpy()
   model=LocalOutlierFactor(n_neighbors=30,metric='precomputed',contamination=.05).fit(dist)
   values=-model.negative_outlier_factor_
   errors[domain+'_canonical_lof']=float(np.max(np.abs(values-obs['density_scores'][0,1].numpy())))
   assert errors[domain+'_canonical_lof']<1e-5,errors
   mask=values>np.quantile(values,.95)
   assert np.array_equal(mask,obs['masks']['canonical_lof_repair'][0].numpy())
   assert torch.equal(obs['masks']['published_density_repair'].sum(-1),obs['masks']['permuted_mask_repair'].sum(-1))
  _,g,ql,gl,_=load_split(split);labels=ql[e['indices']]
  native=base(raw['domains']['sketch']['features']['native'].cuda())
  errors['native_query']=float((native.cpu()-raw['queries']['native']).abs().max());assert errors['native_query']==0.
  for name in ['native','published_density_repair']:
   ap,precision,_,_=per_query_metrics()(raw['queries'][name].cuda(),g,labels,gl,split)
   errors[name+'_AP']=float((ap.cpu()-e['metrics'][name]['ap']).abs().max())
   errors[name+'_precision']=float((precision.cpu()-e['metrics'][name]['precision']).abs().max())
   assert errors[name+'_AP']==errors[name+'_precision']==0.
  checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
  del raw,e,g
 summary=dict(id='density-repair-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,gate_passed=all(r['gate_passed'] for r in reports.values()),
  diagnostic_only=True,full_benchmark=False,
  limits='Only the published anomaly-token repair component is tested. This is not a reproduction of the complete SC-CLIP segmentation method. Density outliers need not be nuisance tokens; selected patch content is reported independently. Fixed1024-query retrieval is not a full-query benchmark.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
