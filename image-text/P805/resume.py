import subprocess as sp,time,sys
from pathlib import Path
run=lambda *xs:sp.run([sys.executable,'-Bu',*xs],check=True)
def fetch(t):
 for r in range(30):
  if all(Path(f'{t}{j}.npz').exists()for j in (0,1)):return
  p=sp.run([sys.executable,'-Bu','transfer.py','abd630',t,'fetch'],capture_output=True,text=True)
  if p.returncode:print(p.stderr[-510:]);
  else:print(p.stdout[-195:]);
  if 'Traceback' in p.stdout:raise ValueError(p.stdout[-580:])
  if all(Path(f'{t}{j}.npz').exists()for j in (0,1)):return
  time.sleep(8)
 raise RuntimeError('fetch failed')
fetch('p805');run('punctuation.py');run('freeze.py');run('build.py','check');run('transfer.py','abd630','p806','launch');fetch('p806');run('report.py')
