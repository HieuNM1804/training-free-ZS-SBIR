from pathlib import Path
import hashlib,json,zipfile
import torch
from scipy.sparse.csgraph import minimum_spanning_tree
import numpy as np
P=Path('/kaggle/working/clip-rank');O=P/'head-support-geometry-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
 p=Path('/proc')/str(pid)/'stat'
 return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

def main():
 torch.set_num_threads(2)
 status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
 source=Path(status['source']);reports={};checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  r=json.loads((O/(split+'.json')).read_text());reports[split]=r
  for name,h in r['source_sha256'].items():assert sha(source/name)==h
  e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True);v=e['values']
  truth=e['truth'];winner=e['winner'];labels=e['labels'];errors=dict(graph=0.,ranks=0.)
  for i in range(len(truth)):
   candidates={max(0,int(truth[i])),int(e['matched'][i]),int(winner[i]),i%601}
   for j in candidates:
    ids=v['head_ids'][i,j].unique();coord=torch.stack([ids//7,ids%7],-1).double().numpy()/6
    dist=np.linalg.norm(coord[:,None]-coord[None,:],axis=-1)
    length=float(minimum_spanning_tree(dist).sum()) if len(ids)>1 else 0.
    errors['graph']=max(errors['graph'],abs(length+float(v['tree_compactness'][i,j])))
  assert errors['graph']<1e-10,errors
  for name in ['logits','tree_compactness','pair_compactness','ink_support']:
   observed={k:[] for k in ['percentile','matched_gap','matched_win']}
   for i in range(len(truth)):
    target=max(0,int(truth[i]));allowed=torch.tensor([j for j in range(601) if j not in [target,int(winner[i])]])
    z=v[name][i];gap=z[target]-z[e['matched'][i]]
    observed['percentile'].append(((z[target]>z[allowed]).double()+.5*(z[target]==z[allowed]).double()).mean())
    observed['matched_gap'].append(gap);observed['matched_win'].append((gap>0).double()+.5*(gap==0).double())
   for key,items in observed.items():
    x=torch.stack(items).double();errors['ranks']=max(errors['ranks'],float((x-e['observations'][name][key]).abs().max()))
    for group,mask in e['groups'].items():
     selected=x[mask];lab=labels[mask]
     macro=float(torch.stack([selected[lab==c].mean() for c in lab.unique()]).mean())
     recorded=r['result']['rows'][name][key][group]
     assert abs(float(selected.mean())-recorded['mean'])<1e-12 and abs(macro-recorded['class_macro'])<1e-12
  assert errors['ranks']<1e-12,errors
  checks[split]=errors
  compact={k:v for k,v in e.items() if k not in ['values','valid']}
  torch.save(compact,O/(split+'-compact-evidence.pt'))
  r['full_evidence_remote']=dict(path=str(O/(split+'-evidence.pt')),sha256=sha(O/(split+'-evidence.pt')))
  print('VERIFIED',split,json.dumps(errors),flush=True)
 summary=dict(id='head-support-geometry-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,gate_passed=all(r['result']['gate_passed'] for r in reports.values()),
  diagnostic_only=True,full_benchmark=False,
  native_correct_geometry_is_degenerate=True,
  limits='Minimum spanning tree compactness is a diagnostic, not semantic evidence by definition. Winner-versus-itself contrasts are zero, so native-correct geometry has trivial maxima and no evidential value. Only native-wrong cohorts enter the screen. Native-score matching and class-balanced comparisons do not establish causal information loss or an eligible retrieval method.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-compact-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
