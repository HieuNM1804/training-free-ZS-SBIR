from access import remote
from pathlib import Path
import json,numpy as np,hashlib
P=Path(__file__).resolve().parent;B=P.parent
compare={}
for i in (0,1):
 d=B/f'P350/residual350a/{i}'
 for path,local in [(f'residual350a/{i}/done.json',d/'done.json'),(f'recovery351a/{i}/encoded.json',B/f'P351/encoded{i}.json'),(f'wrong308a/{i}/encoded.json',B/f'P308/{i}encoded.json'),(f'relay455a/{i}/encoded.json',B/f'P351/encoded{i}.json')]:
  m=json.loads(local.read_text());valid=['nq','model','qsha','beta','bc']+(['indices'] if 'indices' in m else [])+(['n','psha','gallery','names'] if 'gallery' in m else [])
  compare[path]=hashlib.sha256(json.dumps({a:m[a]for a in valid},sort_keys=True).encode()).hexdigest()
 t=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]).astype('<i4');compare[f'residual350a/{i}']=hashlib.sha256(t.tobytes()).hexdigest()
res=remote('''import numpy as np,json,hashlib
p=Path('/kaggle/working');out={}
for key in '''+repr(list(compare))+''':
 f=p/key
 if f.is_file():
  m=json.loads(f.read_text());valid=['nq','model','qsha','beta','bc']+(['indices'] if 'indices' in m else [])+(['n','psha','gallery','names'] if 'gallery' in m else [])
  out[key]=hashlib.sha256(json.dumps({a:m[a] for a in valid},sort_keys=True).encode()).hexdigest()
 elif f.is_dir() and (f/'done.json').exists():out[key]=hashlib.sha256(np.concatenate([np.load(d)['tokens'] for d in sorted(f.glob('part*.npz'))]).astype('<i4').tobytes()).hexdigest()
print(json.dumps(out))''')
actual=json.loads(res)
for k in compare:print(k,'OK' if actual.get(k)==compare[k] else 'WAIT' if k not in actual else 'MISMATCH')
if actual==compare:(P/'recovery.json').write_text(json.dumps(actual,indent=2))
else:
 print(remote("for d in Path('/kaggle/working').glob('*/*/log'):print(str(d),d.read_text()[-96:],len(list(d.parent.glob('part*.npz'))))"))
