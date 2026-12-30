from kernel import SketchKernel
from pathlib import Path as P
import subprocess as sp,sys,time,json
for j in range(65):
 with SketchKernel()as k:
  vals=json.loads(k.run('''p=Path('/kaggle/working/abd630');print(json.dumps([[(p/i/'init.log').read_text()[-500:],(p/i/'p871.npz').exists(),(p/f'frozen{i}.pt').exists()] for i in ['0','1']]))'''))
 if j%4==0 or 'Error' in str(vals):print(j,vals)
 if any('Error'in x[0] for x in vals):raise RuntimeError('init')
 if all(x[1] and x[2]and 'done' in x[0] for x in vals):break
 time.sleep(9)
else:raise RuntimeError('not ready')
for run in [['transfer.py','abd630','p924b','launch'],['fetch.py','p924b'],['report924b.py']]:sp.run([sys.executable,'-Bu',*run],check=True)
