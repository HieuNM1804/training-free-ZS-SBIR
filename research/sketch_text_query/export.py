from pathlib import Path
import json,torch,hashlib,numpy as np,zipfile,sys
P=Path('/kaggle/working/clip-rank');folder=sys.argv[1];O=P/folder
assert (O/'complete.json').exists()
summary={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
 j=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True);base=torch.load(P/'original-only-baseline'/(split+'.pt'),weights_only=True)
 assert torch.equal(x['query_labels'],base['query_labels']) and torch.equal(x['gallery_labels'],base['gallery_labels'])
 assert len(x['query_labels'])=={'sketchy_1':14179,'sketchy_2':12694,'tuberlin':2130}[split]
 y=x['query_labels'].numpy();cs=np.unique(y);counts=np.array([(y==c).sum() for c in cs]);ix=np.random.default_rng(42).integers(len(cs),size=(2000,len(cs)))
 for name,row in j['reports'].items():
  ap=x[name+'_ap'];assert len(ap)==len(y) and row['canonical_max_error']<2e-6
  d=(ap-base['ap']).double().numpy();sm=np.array([d[y==c].sum() for c in cs]);draws=100*sm[ix].sum(1)/counts[ix].sum(1)
  row['delta_baseline']=float(100*d.mean());row['ci95']=np.quantile(draws,[.025,.975]).tolist()
 summary[split]=j
(O/'summary.json').write_text(json.dumps(summary,indent=2))
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.iterdir() if f.suffix in ['.py','.pt','.json'] and f.name!='manifest.json'}
(O/'manifest.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in O.iterdir():
  if f.suffix in ['.py','.pt','.json','.log'] and f.name not in ['drawing.pt','photo.pt']:z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('RESULTS',json.dumps({s:{k:round(v['mAP'],5) for k,v in j['reports'].items()} for s,j in summary.items()}));print('EXPORT',json.dumps({'bytes':len(raw),'chunks':(len(raw)+119999)//120000,'sha256':hashlib.sha256(raw).hexdigest()}))
