# Offline evaluator. Visual inspection only after scores are fixed.
import sys,hashlib,json,io,numpy as np,base64
from pathlib import Path
from PIL import Image
from experiments.one_sketch.evaluate import data,INPUT,pixels
sha=lambda b:hashlib.sha256(b).hexdigest()
for k in [0,1]:
 d=Path(f'/kaggle/working/cause236{"ba"[k]}/{k}');m=json.loads((d/'done.json').read_text())
 photos,queries=[sorted(map(Path,data.collect_paths(INPUT,m['names'],u)[0])) for u in ['photo','sketch']]
 for key,items in [('qsha',queries),('psha',photos)]:assert sha('\n'.join(p.relative_to(INPUT).as_posix()for p in items).encode())==m[key]
 def item(p):
  a=io.BytesIO();Image.fromarray(pixels(p)).save(a,format='PNG');return [p.parent.name,base64.b64encode(a.getvalue()).decode()]
 case=[]
 for info in choices[k]:
  i,ref,alt=info['i'],info['ref'],info['alt']; path=d/('part%05d.npz'%min(250*(1+i//250),len(queries)))
  with np.load(path)as z:
   p1,p2=[photos[z['top'][i%250,j]] for j in (ref,alt)]
   assert info['a']==int(z['x'][i%250,ref,-1]) and info['b']==int(z['x'][i%250,alt,-1])
  case.append(dict(info,images=[item(p)for p in [queries[i],p1,p2]]))
 (d/'inspection.json').write_text(json.dumps(case))
