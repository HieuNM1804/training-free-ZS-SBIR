from pathlib import Path
import hashlib,json,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'routing-enrichment-v1'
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
  e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
  v=e['values'];truth=e['truth'];labels=e['labels'];winner=e['winner'];errors={}
  assert torch.equal(v['logits'].argmax(-1),winner)
  assert v['standardized'].shape==(1024,601)
  for name,var in [('standardized','variance'),('independent_standardized','independent_variance')]:
   variance=v[var];zero=variance==0
   expected=torch.where(zero,0.,v['enrichment']/variance.clamp_min(torch.finfo(torch.float64).tiny).sqrt())
   errors[name]=float((expected-v[name]).abs().max());assert errors[name]<1e-12
  for name in ['logits','enrichment','standardized','independent_standardized']:
   percentile=[];win=[];gap=[]
   for i in range(1024):
    target=max(0,int(truth[i]));allowed=torch.tensor([j for j in range(601) if j not in [target,int(winner[i])]])
    nearest=allowed[(v['logits'][i,allowed]-v['logits'][i,target]).abs().argmin()]
    assert nearest==e['matched'][i]
    z=v[name][i];d=z[target]-z[nearest]
    percentile.append(((z[target]>z[allowed]).double()+.5*(z[target]==z[allowed]).double()).mean())
    gap.append(d);win.append((d>0).double()+.5*(d==0).double())
   for key,value in [('percentile',torch.stack(percentile)),('matched_win',torch.stack(win)),('matched_gap',torch.stack(gap))]:
    errors[name+'_'+key]=float((value-e['observations'][name][key]).abs().max())
    for group,mask in e['groups'].items():
     selected=value[mask];lab=labels[mask]
     macro=float(torch.stack([selected[lab==c].mean() for c in lab.unique()]).mean())
     row=r['result']['rows'][name][key][group]
     assert abs(float(selected.mean())-row['mean'])<1e-12 and abs(macro-row['class_macro'])<1e-12
  assert max(errors.values())<1e-12,errors
  checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
 summary=dict(id='routing-enrichment-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,gate_passed=all(r['result']['gate_passed'] for r in reports.values()),
  diagnostic_only=True,full_benchmark=False,
  limits='Exact permutation moments provide a mathematical null, not a physical model of random image locations. Frozen affine contributions do not include nonlinear counterfactual responses. Reported specificity is diagnostic and does not establish retrieval improvement.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
