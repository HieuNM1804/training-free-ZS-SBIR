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
 out=[]
 for pair in flips:
  m=pair[k];i=m['i'];ph=photos[m['photo']];q=queries[i]
  assert ph.parent.name==m['top'] and q.parent.name==m['label']
  out.append([item(q),item(ph)])
 (d/'flips.json').write_text(json.dumps(out))
