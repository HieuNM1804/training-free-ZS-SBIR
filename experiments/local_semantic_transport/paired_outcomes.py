from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import torch
O=Path('/kaggle/working/clip-rank/local-semantic-transport-v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);report={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  e=torch.load(O/(split+'-evidence.pt'),weights_only=True)
  s=e['scores'];gain=s['transport']-s['independent'];labels=e['labels']
  assert float(gain.min())>=-1e-8
  change=gain[:,0]-gain[:,1]
  margin0=s['independent'][:,0]-s['independent'][:,1]
  margin1=s['transport'][:,0]-s['transport'][:,1]
  assert torch.allclose(change,margin1-margin0,atol=1e-15,rtol=0)
  classes=labels.unique();macro=lambda v:float(torch.stack([v[labels==c].double().mean() for c in classes]).mean())
  row=dict(positive_gain=float(gain[:,0].mean()),negative_gain=float(gain[:,1].mean()),
   mean_margin_change=float(change.mean()),class_macro_margin_change=macro(change),
   negative_gains_more_class_macro=macro(gain[:,1]>gain[:,0]),
   correct_to_wrong=int(((margin0>1e-7)&(margin1 < -1e-7)).sum()),
   wrong_to_correct=int(((margin0 < -1e-7)&(margin1>1e-7)).sum()),
   limitation='Posthoc diagnostic: aggregate mean margin and pair decisions need not move in the same direction. No new setting is selected.')
  a=gain.numpy();independent=float(np.mean([np.mean((a[:,0]-a[:,1])[labels.numpy()==int(c)]) for c in classes]))
  assert abs(independent-row['class_macro_margin_change'])<1e-14
  report[split]=row
 (O/'paired-outcomes.json').write_text(json.dumps(report,indent=2));print('OUTCOMES',json.dumps(report),flush=True)
 files=list(O.glob('*.json'))+list(O.glob('*.log'))+list(O.glob('*-evidence.pt'))
 source=Path(json.loads((O/'pipeline.json').read_text())['source'])
 files += [p for p in source.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 members={str(p.relative_to(O)):p.read_bytes() for p in files}
 members['paired-outcomes-source.py']=Path(__file__).read_bytes()
 archive=O/'evidence-audited.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for n,b in members.items():z.writestr(n,b)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in members.items()},indent=2))
 print('ARCHIVE',sha(archive),archive.stat().st_size,flush=True)
if __name__=='__main__':main()
