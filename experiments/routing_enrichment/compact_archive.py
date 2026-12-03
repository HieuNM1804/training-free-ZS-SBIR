"""Keep full candidate matrices on Kaggle and archive per-query diagnostics locally."""
from pathlib import Path
import hashlib,json,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'routing-enrichment-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 summary=json.loads((O/'compact-summary.json').read_text());assert summary['status']=='complete'
 full={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  p=O/(split+'-evidence.pt');e=torch.load(p,weights_only=True,map_location='cpu')
  compact={k:v for k,v in e.items() if k not in ['values','valid']}
  compact['zero_variance_per_query']=e['values']['zero'].sum(-1)
  compact['independent_zero_variance_per_query']=e['values']['independent_zero'].sum(-1)
  torch.save(compact,O/(split+'-compact-evidence.pt'))
  full[split]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
 summary['full_matrices_remote']=full
 (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
 files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
  (p.suffix in ['.json','.py','.log'] or p.name.endswith('-compact-evidence.pt'))}
 archive=O/'compact-evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for name,data in files.items():z.writestr(name,data)
  z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
 print('COMPACT_ARCHIVE',json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),members=len(files))),flush=True)

if __name__=='__main__':main()
