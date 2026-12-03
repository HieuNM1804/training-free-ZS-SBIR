from pathlib import Path
import hashlib,json,os,sys,zipfile
import numpy as np
import torch
from scipy.spatial.distance import cdist
P=Path('/kaggle/working/clip-rank');O=P/'patch-semantic-dependence-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def center(x):
 h=np.eye(8)-np.ones((8,8))/8
 return h@cdist(x.T,x.T)@h
def cosine(x,y):
 a=x.ravel();b=y.ravel();return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
def main():
 torch.set_num_threads(2);status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete'
 p=Path('/proc')/str(status['pid'])/'stat';assert not p.exists() or p.read_text().split(') ',1)[1].split()[0]=='Z'
 from local_audit import validate_local
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 local_errors=validate_local(O,P/'baseline-k8-sum-branch/package',P)
 reports={};checks={};gen=torch.Generator().manual_seed(137)
 perm=torch.stack([torch.randperm(49,generator=gen) for _ in range(8)],-1).numpy();columns=np.arange(8)[None,:]
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  e=torch.load(O/(split+'-evidence.pt'),weights_only=True);raw=torch.load(O/(split+'-profiles.pt'),weights_only=True)
  profiles=raw['profiles'];rebuilt={k:np.empty((1024,2)) for k in ['dependence','mean_profile','covariance','shuffled_dependence']}
  for i in range(1024):
   for j in range(2):
    a=profiles['sketch'][i,j].numpy();b=profiles['photo'][i,j].numpy()
    ac=a-a.mean(0);bc=b-b.mean(0)
    values=[cosine(center(a),center(b)),cosine(a.mean(0),b.mean(0)),cosine(ac.T@ac,bc.T@bc),cosine(center(a[perm,columns]),center(b[perm,columns]))]
    for name,value in zip(rebuilt,values):rebuilt[name][i,j]=value
  errors={name:float(np.max(np.abs(value-e['scores'][name].numpy()))) for name,value in rebuilt.items()}
  assert max(errors.values())<1e-10,errors
  report=json.loads((O/(split+'.json')).read_text());labels=e['labels'].numpy();failed=e['failed'].numpy()
  for name,value in rebuilt.items():
   delta=value[:,0]-value[:,1];success=(delta>1e-7).astype(float)+.5*(np.abs(delta)<=1e-7)
   for cohort,mask in [('all',np.ones(1024,dtype=bool)),('native_failed',failed)]:
    macro=np.mean([success[mask&(labels==c)].mean() for c in np.unique(labels[mask])])
    assert abs(macro-report['results'][name][cohort]['class_macro'])<1e-12
  reports[split]=report;checks[split]=errors;print('VERIFIED',split,errors,flush=True)
 summary=dict(id='patch-semantic-dependence-v1',status='verified',results=reports,verified=checks,local_verified=local_errors,
  gate_passed=all(r['gate_passed'] for r in reports.values()),diagnostic_only=True,full_benchmark=False,
  limitation='Label-selected hard pairs do not establish full-benchmark mAP. Public text defines channels; no learned DeepBDC projection is used.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 source=Path(status['source'])
 files=list(O.glob('*.json'))+list(O.glob('*.log'))+list(O.glob('*-evidence.pt'))+[p for p in source.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(O)))
  z.writestr('manifest.json',json.dumps({str(p.relative_to(O)):sha(p) for p in files},indent=2))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files)+1)),flush=True)

if __name__=='__main__':main()
