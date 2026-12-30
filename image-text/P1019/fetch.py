import subprocess as sp,time,sys
from pathlib import Path
run=lambda *xs:sp.run([sys.executable,'-Bu',*xs],check=True)
def fetch(t):
 for r in range(135):
  if all(Path(f'{t}{j}.npz').exists()for j in (0,1)):return
  p=sp.run([sys.executable,'-Bu','transfer.py','abd630',t,'fetch'],capture_output=True,text=True)
  if p.returncode:print(p.stderr[-510:]);
  else:print(p.stdout[-195:]);
  if 'Traceback' in p.stdout or 'Error' in p.stdout:raise ValueError(p.stdout[-580:])
  if all(Path(f'{t}{j}.npz').exists()for j in (0,1)):return
  time.sleep(15)
 raise RuntimeError('fetch failed')

if __name__=='__main__':fetch(sys.argv[1])
