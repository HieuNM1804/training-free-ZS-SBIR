import sys,subprocess as sp,time
from pathlib import Path
run=lambda *v:sp.run([sys.executable,'-Bu',*v],check=True)
for i in range(50):
 run('transfer.py','abd630','p805','fetch')
 if all(Path(f'p805{j}.npz').exists()for j in range(2)):break
 time.sleep(7)
else:raise RuntimeError('pilot incomplete')
run('freeze.py');run('build.py','check');run('transfer.py','abd630','p806','launch')

for i in range(50):
 run('transfer.py','abd630','p806','fetch')
 if all(Path('p806%d.npz'%j).exists()for j in range(2)):break
 time.sleep(7)
else:raise RuntimeError('validation incomplete')
print('complete')
