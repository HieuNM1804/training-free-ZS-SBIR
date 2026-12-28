from audit import *
from kernel import SketchKernel
import time,subprocess
for j in range(28):
 with SketchKernel() as b:state=json.loads(b.run("print(json.dumps([[(p/'encoded.json').exists(),(p/'log').read_text()[-145:],[(f.name,f.stat().st_size//131500)for f in p.glob('*.bin')]]for p in [Path('/kaggle/working/wrong308a')/str(i)for i in (0,1)]]))"))
 print(j,state,flush=True)
 if all(s[0] for s in state):break
 if any('Error' in s[1]for s in state):sys.exit(2)
 time.sleep(46)
else:sys.exit(3)
subprocess.run([sys.executable,'-Bu','run.py','launch'],check=True)
for j in range(10):
 time.sleep(38)
 subprocess.run([sys.executable,'-Bu','run.py','check'],check=True)
 if all((A/f'terms{k}.npz').exists()for k in [0,1]):
  subprocess.run([sys.executable,'-Bu','report.py'],check=True);break
