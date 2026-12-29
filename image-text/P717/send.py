from kernel import *
from pathlib import Path
R=Path(__file__).resolve().parent
with SketchKernel() as k:
 for local,remote in [('ids.npz','ids717.npz'),('b1.py','b1_717.py')]:
  b=(R/local).read_bytes();h=hashlib.sha256(b).hexdigest()
  for j in range(0,len(b),14000):
   msg=k.run(f"""p=Path('/kaggle/working/abd630/{remote}');q=p.with_suffix('.part');b=base64.b64decode('{base64.b64encode(b[j:j+14000]).decode()}')
if p.exists():print(hashlib.sha256(p.read_bytes()).hexdigest())
else:
 with q.open('{'wb' if not j else 'ab'}') as f:assert f.tell()=={j};f.write(b)
 if q.stat().st_size=={len(b)}:assert hashlib.sha256(q.read_bytes()).hexdigest()=='{h}';q.rename(p);print('{h}')
 else:print(q.stat().st_size)""")
   if msg==h:break
  assert msg==h;print(remote,h)
