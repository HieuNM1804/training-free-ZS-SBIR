from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import kron,eye,csr_matrix,vstack
P=Path('/kaggle/working/clip-rank');O=P/'local-semantic-transport-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete'
 p=Path('/proc')/str(status['pid'])/'stat';assert not p.exists() or p.read_text().split(') ',1)[1].split()[0]=='Z'
 constraints=vstack([kron(eye(49),csr_matrix(np.ones((1,49)))),kron(csr_matrix(np.ones((1,49))),eye(49))]).tocsr()
 reports={};checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  report=json.loads((O/(split+'.json')).read_text());path=O/(split+'-raw.pt');assert sha(path)==report['raw']['sha256']
  raw=torch.load(path,weights_only=False);e=torch.load(O/(split+'-evidence.pt'),weights_only=True)
  errors=dict(marginal=0.,negative=0.,dual=0.,gap=0.,score=0.,independent=0.,alternate_solver=0.,fixture=0.)
  for index,record in enumerate(raw['records']):
   a=record['a'];b=record['b'];i=record['row'];j=record['side']
   for label in ['transport','permuted_transport']:
    cost=record[label]['cost'];cert=record[label]['certificate'];plan=np.zeros((49,49))
    np.add.at(plan,(cert['rows'],cert['cols']),cert['mass'])
    primal=np.sum(plan*cost);dual=a@cert['u']+b@cert['v']
    values=dict(marginal=max(np.max(np.abs(plan.sum(1)-a)),np.max(np.abs(plan.sum(0)-b))),
     negative=max(0.,-plan.min()),dual=max(0.,np.max(cert['u'][:,None]+cert['v'][None,:]-cost)),
     gap=abs(primal-dual),score=abs(-primal-float(e['scores'][label][i,j])))
    for key,value in values.items():errors[key]=max(errors[key],float(value))
    if label=='transport':errors['independent']=max(errors['independent'],abs(-a@cost@b-float(e['scores']['independent'][i,j])))
    if index<4:
     answer=linprog(cost.T.ravel(),A_eq=constraints,b_eq=np.r_[b,a],bounds=(0,None),method='highs-ipm')
     assert answer.success;errors['alternate_solver']=max(errors['alternate_solver'],abs(primal-answer.fun))
  f=raw['fixtures'];direct=np.maximum(0.,1-np.einsum('bik,bjk->bij',f['sketch_root'].numpy(),f['photo_root'].numpy()))
  errors['fixture']=max(float(np.max(np.abs(direct[j]-raw['records'][j]['transport']['cost']))) for j in range(2))
  assert max(errors.values())<1e-7,errors
  labels=e['labels'].numpy();failed=e['failed'].numpy()
  for name,score in e['scores'].items():
   value=score.numpy();delta=value[:,0]-value[:,1]
   success=(delta>1e-7).astype(float)+.5*(np.abs(delta)<=1e-7)
   for cohort,mask in [('all',np.ones(len(labels),dtype=bool)),('native_failed',failed)]:
    macro=np.mean([success[mask&(labels==c)].mean() for c in np.unique(labels[mask])])
    assert abs(macro-report['results'][name][cohort]['class_macro'])<1e-12
  reports[split]=report;checks[split]=errors;print('VERIFIED',split,errors,flush=True)
 summary=dict(id='local-semantic-transport-v1',status='verified',results=reports,verified=checks,
  gate_passed=all(r['gate_passed'] for r in reports.values()),diagnostic_only=True,full_benchmark=False,
  limitation='Pair-local optimal transport does not use gallery population statistics. An optimum certificate establishes the distance calculation, not correct semantic correspondence or full retrieval performance.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2));source=Path(status['source'])
 files=list(O.glob('*.json'))+list(O.glob('*.log'))+list(O.glob('*-evidence.pt'))+[p for p in source.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(O)))
  z.writestr('manifest.json',json.dumps({str(p.relative_to(O)):sha(p) for p in files},indent=2))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files)+1)),flush=True)

if __name__=='__main__':main()
