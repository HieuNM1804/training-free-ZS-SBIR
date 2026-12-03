from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import logsumexp
P=Path('/kaggle/working/clip-rank');O=P/'routing-information-cost-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

def independent(response,constant,logprior):
 a=logprior-logsumexp(logprior,axis=-1,keepdims=True)
 initial=constant+(np.exp(a)*response).sum();maximum=constant+response.max(-1).sum()
 if initial>=0:return 0.
 if maximum<=1e-10:return np.inf
 def margin(lam):
  x=a+lam*response;lp=x-logsumexp(x,axis=-1,keepdims=True)
  return constant+(np.exp(lp)*response).sum()
 upper=1.
 for _ in range(64):
  if margin(upper)>=0:break
  upper*=2
 assert margin(upper)>=0
 lam=brentq(margin,0.,upper,xtol=1e-12,rtol=1e-13)
 x=a+lam*response;lp=x-logsumexp(x,axis=-1,keepdims=True)
 return (np.exp(lp)*(lp-a)).sum()

def main():
 torch.set_num_threads(2)
 status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
 source=Path(status['source']);reports={};checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  r=json.loads((O/(split+'.json')).read_text());reports[split]=r
  for name,h in r['source_sha256'].items():assert sha(source/name)==h
  e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
  data={k:v.numpy() for k,v in e['data'].items()};errors={}
  for prior in ['native','uniform']:
   costs=[]
   for i in range(len(data['constant'])):
    lp=data['log_prior'][i] if prior=='native' else np.zeros_like(data['log_prior'][i])
    costs.append([independent(data['response'][i,j],data['constant'][i,j],lp) for j in range(2)])
   costs=np.array(costs);saved=e['results'][prior]['cost'].numpy().reshape(-1,2)
   assert np.array_equal(np.isfinite(costs),np.isfinite(saved))
   finite=np.isfinite(costs);errors[prior]=float(np.max(np.abs(costs[finite]-saved[finite])))
   assert errors[prior]<1e-8,errors
   wins=(costs[:,0]<costs[:,1]).astype(float)+.5*(costs[:,0]==costs[:,1])
   labels=e['labels'].numpy();macro=float(np.mean([wins[labels==k].mean() for k in np.unique(labels)]))
   assert abs(macro-r['summary'][prior]['class_macro_win'])<1e-12
  checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
 summary=dict(id='routing-information-cost-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,gate_passed=all(r['gate_passed'] for r in reports.values()),
  diagnostic_only=True,deployable=False,full_benchmark=False,
  limits='Relative entropy is computed under a frozen-readout relaxation. Labels select true-versus-control comparisons. Root finding solves a scalar convex certificate without fitting neural parameters. No retrieval method or generalization claim follows from these comparisons.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
