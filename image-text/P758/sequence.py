import sys,subprocess as sp,time
from pathlib import Path
run=lambda *v:sp.run([sys.executable,'-Bu',*v],check=True)
for i in range(22):
 run('transfer.py','abd630','p758','fetch')
 if all(Path(f'p758{j}.npz').exists()for j in range(2)):break
 time.sleep(12)
else:raise RuntimeError('pilot incomplete')
run('freeze.py');run('build.py','check');run('transfer.py','abd630','p759','launch')

for i in range(22):
 run('transfer.py','abd630','p759','fetch')
 if all(Path('p759%d.npz'%j).exists()for j in range(2)):break
 time.sleep(12)
else:raise RuntimeError('validation incomplete')
run('report.py')
