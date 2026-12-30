import sys,json
from pathlib import Path
sys.path[:0]=['../../../.review','../P1052']
from kernel import SketchKernel
with SketchKernel() as k:
 t=k.run('''import numpy as np
p=Path('/kaggle/working/fp1058a');out=[]
for i in (1,2):
 d=p/f'split{i}';info=json.loads((d/'check.json').read_bytes());s=dict(split=i,total=info['nquery'],log=(p/f'log{i}').read_text().splitlines()[-2:]);f=next((f for f in sorted(d.glob('*.npz'),reverse=True) if f.with_suffix('.json').is_file()),None)
 if f:
  assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads(f.with_suffix('.json').read_bytes())['sha'];z=np.load(f);m=z['metrics'];y=z['label'];assert np.isfinite(m).all();a=(100*m.astype(float).mean(0)).round(5);s.update(n=len(m),nclasses=len(info['names']),classes={info['names'][j]:int(sum(y==j)) for j in np.unique(y)},models=dict(zip(z['modes'].tolist(),a.tolist())))
 out.append(s)
print(json.dumps(out))''');print(t);json.loads(t);Path('progress.json').write_text(t+'\n')

