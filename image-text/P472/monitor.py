from audit import *
import subprocess,time
from kernel import SketchKernel
for j in range(50):
 with SketchKernel()as k:
  state=json.loads(k.run('''ds=[Path('pairs472a',str(i)) for i in range(2)]
print(json.dumps([[(d/'encoded.json').exists(),Path('/proc',(d/'pid').read_text()).exists(),(d/'features.bin').stat().st_size if (d/'features.bin').exists() else 0,(d/'log').read_text()[-110:]]for d in ds]))'''))
 print(state,flush=True)
 if all(s[0] for s in state):break
 assert all(s[0] or s[1] for s in state)
 time.sleep(22)
else:raise RuntimeError('observe existing pair jobs again')
for cmd in ('launch',*['check']*20):
 subprocess.run([sys.executable,'-Bu','run.py',cmd],check=True)
 if all((A/f'{i}.npz').exists() for i in (0,1)):break
 time.sleep(15)
