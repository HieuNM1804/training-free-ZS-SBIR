from audit import *
from kernel import SketchKernel
import time,base64,subprocess
with SketchKernel() as k:
 print(k.run('''print(sp.getoutput('nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv'))
for j in ('0','1'):
 d=Path('refine468a')/j;p=(d/'pid').read_text();print(j,p,Path('/proc',p).exists(),(d/'factor469.log').read_text()[-700:]);print([a.name for a in d.iterdir()])'''))
for _ in range(12):
 subprocess.run([sys.executable,'-Bu','run.py','check'],check=True)
 if all((A/f'{j}.npz').exists()for j in (0,1)):break
 with SketchKernel() as k:
  state=k.run('''print(any(Path('/proc',(d/'pid').read_text()).exists() for d in Path('refine468a').glob('[01]')))''')
 if state!='True':break
 time.sleep(18)
if all((A/f'{j}.npz').exists()for j in (0,1)):
 with SketchKernel() as k:
  for i in range(2):
   p=f'refine468a/{i}/p468.npz';n,h=json.loads(k.run(f"p=Path('{p}');print(json.dumps([p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()]))"));b=b''.join(base64.b64decode(k.run(f"print(base64.b64encode(Path('{p}').read_bytes()[{a}:{a+45000}]).decode())"),validate=True)for a in range(0,n,45000));assert len(b)==n and hashlib.sha256(b).hexdigest()==h;dest=A/f'replay{i}.npz';dest.write_bytes(b);ref=np.load(A.parent/f'P468/{i}.npz');re=np.load(dest);print('replay max AP error',i,abs(ref['scores']-re['scores']).max());assert all(np.array_equal(ref[u],re[u])for u in ('scores','hit','y'))
 subprocess.run([sys.executable,'-Bu','report.py'],check=True)
