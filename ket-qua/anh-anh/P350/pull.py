from access import *
A=Path(__file__).resolve().parent
from access import get
import numpy as np

def pull(key):
 root=A/key;root.mkdir(exist_ok=True)
 while True:
  state=json.loads(remote(f'''local238=Path('/kaggle/working/{key}')
print(json.dumps([[(p/'log').read_text()[-500:],(p/'done.json').exists(),[(f.name,hashlib.sha256(f.read_bytes()).hexdigest())for f in sorted(p.glob('part*.npz'))]] for p in (local238/'0',local238/'1')]))'''))
  print(time.ctime(),[r[0][-75:] for r in state],flush=True)
  for k,(s,done,items) in enumerate(state):
   if 'Error' in s or 'Traceback' in s:raise RuntimeError(s)
   d=root/str(k);d.mkdir(exist_ok=True);src=f'/kaggle/working/{key}/{k}/'
   for name,digest in items if done else items[:-1]:
    f=d/name
    if not f.exists():
     try:
      b=base64.b64decode(remote(f"print(base64.b64encode(Path('{src+name}').read_bytes()).decode())").strip(),validate=True)
      assert sha(b)==digest;f.write_bytes(b)
     except Exception:get(src+name,f)
    assert sha(f.read_bytes())==digest
   if done:
    get(src+'done.json',d/'done.json');(d/'checksums.json').write_text(json.dumps(items))
  if all(r[1]for r in state):return
  time.sleep(20)
if __name__=='__main__':pull(sys.argv[1])





