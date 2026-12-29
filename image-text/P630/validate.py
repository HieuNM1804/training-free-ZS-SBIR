from audit import *
from kernel import SketchKernel
import subprocess as sp,time
with SketchKernel() as kernel:
 r=json.loads(kernel.run('''print(json.dumps([[(p/'encode.log').read_text()[-700:],(p/'cache.json').is_file(),Path('/proc/'+str(j)).exists(),[x.name for x in p.glob('d63*.log')]]for j,p in enumerate([Path('/kaggle/working/abd630/0'),Path('/kaggle/working/abd630/1')],290)]))'''));print(r);(A/'evidence.json').write_text(json.dumps(r))
if all(a[1] for a in r):
 for task in ['d630','d631']:
  args=[sys.executable,'-Bu','remote.py','abd630',task]
  if all(task+'.log' not in a[3] for a in r):sp.run(args+['launch'],check=True);time.sleep(12)
  sp.run(args+['check'],check=True)
