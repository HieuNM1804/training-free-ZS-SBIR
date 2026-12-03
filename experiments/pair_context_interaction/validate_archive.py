from pathlib import Path
import hashlib,json,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'pair-context-interaction-v1'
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
  e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True);c=e['components'];s=e['scores']
  interaction=(c['joint']-c['photo_null'])-(c['sketch_null']-c['grand'])
  errors=dict(interaction=float((interaction-s['interaction']).abs().max()),
   decomposition=float((interaction+s['sketch_main']+s['photo_main']+c['grand']-c['joint']).abs().max()))
  assert max(errors.values())<1e-12,errors
  previous=P/'pair-patch-context-v1'/(split+'-evidence.pt')
  assert sha(previous)==r['dependencies']['evidence']
  old=torch.load(previous,map_location='cpu',weights_only=True)
  assert torch.equal(s['native'],old['scores']['native']) and torch.equal(e['pairs'],old['pairs'])
  errors['contextual_replay']=float((s['contextual']-old['scores']['all']).abs().max());assert errors['contextual_replay']<1e-6
  for name,score in s.items():
   margins=score[:,0]-score[:,1];success=(margins>1e-7).double()+.5*(margins.abs()<=1e-7).double()
   for group,mask in e['groups'].items():
    labels=e['labels'][mask];selected=success[mask]
    macro=float(torch.stack([selected[labels==k].mean() for k in labels.unique()]).mean())
    row=r['results'][name][group]
    assert len(selected)==row['count'] and abs(float(selected.mean())-row['success'])<1e-12 and abs(macro-row['class_macro'])<1e-12
  primary=r['results']['interaction'];native=r['results']['native']
  assert r['gate_passed']==(primary['all']['class_macro']>native['all']['class_macro'] and primary['native_failure']['class_macro']>.5)
  checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
 summary=dict(id='pair-context-interaction-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
  results=reports,verified=checks,gate_passed=all(r['gate_passed'] for r in reports.values()),
  diagnostic_only=True,full_benchmark=False,
  limits='Four-term interaction uses a fixed white null and removes additive effects without tuning. Hard pairs are label-selected and native-failure cohorts are conditioned on the baseline error, so success on that cohort alone is not evidence of an independent corrective signal. No full-retrieval claim.')
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
