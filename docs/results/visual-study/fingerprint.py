from pathlib import Path
import numpy as np,hashlib,json,csv
from collections import defaultdict
r=Path('ket-qua/anh-anh')
sha=lambda b:hashlib.sha256(b).hexdigest();read=lambda p:json.loads(p.read_bytes())
rows=[];groups=defaultdict(list);ids=None
for d in sorted(r.glob('P*/metrics.csv')):
 t=d.parent.name
 if t>'P144':continue
 D=d.parent;files=sorted((D/'segments').glob('*/*.json'))
 if len(files)!=142:continue
 scores=list(csv.DictReader(d.read_text('utf-8-sig').splitlines()));names=[x['mode'] for x in scores];assert len(names)==len(set(names));a=[];keys=[]
 for k in files:
  m=read(k);assert m['modes']==names and sha(k.with_suffix('.npz').read_bytes())==m['sha']
  with np.load(k.with_suffix('.npz'))as z:
   keys.extend(z['sketches'].tolist());a.append(np.stack([z[x]for x in ('ap_all','ap200','hits200','p100')],-1).astype('<f8'))
 assert len(keys)==len(set(keys))==14179
 h=sha('\n'.join(sorted(keys)).encode());assert ids is None or ids==h;ids=h
 X=np.concatenate(a)[np.argsort(keys)];assert np.isfinite(X).all();assert np.allclose(X[:,:,0].mean(0)*100,[float(b['mAP'])for b in scores],atol=1e-5)
 for j,name in enumerate(names):
  sign=sha(X[:,j,:].tobytes());groups[sign].append(t+'/'+name);rows.append((t,name,scores[j]['mAP'],sign))
 print(t,len(names),flush=True)
findings=[(k,v) for k,v in groups.items() if len(set(a.split('/')[1]for a in v))>1]
print(len(rows),len(groups),len(findings),[v[:6]for k,v in findings][:18]);Path('ext1-fingerprints.json').write_text(json.dumps({'rows':rows,'id':ids,'groups':groups}))
