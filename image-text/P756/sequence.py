import sys,subprocess as sp,time
from pathlib import Path
run=lambda *v:sp.run([sys.executable,'-Bu',*v],check=True)
for i in range(10):
 run('transfer.py','abd630','p756','fetch')
 if all(Path(f'p756{j}.npz').exists()for j in range(2)):break
 time.sleep(20)
else:raise RuntimeError('pilot incomplete')
run('freeze.py');run('build.py','check');run('transfer.py','abd630','p757','launch')
