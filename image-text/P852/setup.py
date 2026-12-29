from kernel import SketchKernel
from pathlib import Path
import hashlib,base64
with SketchKernel() as k:
 for local,remote in [('../P717/ids.npz','ids717.npz'),('rows0.npz','0/rows852.npz'),('rows1.npz','1/rows852.npz')]:
  b=Path(local).read_bytes();h=hashlib.sha256(b).hexdigest();d='/kaggle/working/abd630/'+remote
  if k.run(f"f=Path('{d}');print(hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else '-')")==h:continue
  for j in range(0,len(b),23000):
   data=base64.b64encode(b[j:j+23000]).decode();print(k.run(f"f=Path('{d}');assert (not f.exists() if {j}==0 else f.stat().st_size=={j});print(f.open('ab').write(base64.b64decode('{data}')))"))
  assert k.run(f"print(hashlib.sha256(Path('{d}').read_bytes()).hexdigest())")==h
