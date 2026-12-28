from kernel import SketchKernel
from audit import *
import base64,time
def fetch(k,i):
 root=f'/kaggle/working/hold488a/{i}'
 s=k.run(f'''d=Path('{root}');f=d/'p488.npz';print(json.dumps([(d/'log').read_text()[-900:],hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None,f.stat().st_size if f.exists() else 0]))''')
 log,h,n=json.loads(s);print(i,log[-650:],flush=True)
 if 'Error' in log or 'Traceback' in log:raise RuntimeError(log)
 if not n or 'done' not in log:return False
 for f,dest in [('p488.npz',f'{i}.npz'),('encoded.json',f'encoded{i}.json'),('log',f'log{i}.txt')]:
  data=b''.join(base64.b64decode(k.run(f"print(base64.b64encode(Path('{root}/{f}').read_bytes()[{a}:{a+45000}]).decode())"),validate=True) for a in range(0,n if f.startswith('p488')else 1,45000));p=A/dest
  if f.startswith('p488'): assert len(data)==n and hashlib.sha256(data).hexdigest()==h
  if p.exists():assert p.read_bytes()==data
  else:p.write_bytes(data)
 return True
if __name__=='__main__':
 pending=[0,1]
 for _ in range(20):
  with SketchKernel() as k:pending=[i for i in pending if not fetch(k,i)]
  if not pending:break
  time.sleep(12)
 assert not pending
