import time
from audit import *
rows=[['split','measure','group','n','term','base','delta','lo','hi','won','C','up','down']]
for k in (0,1):
 f=A/f'{k}.npz'
 if not f.exists():
  from access import get,remote
  root=f'/kaggle/working/recovery351a/{k}/'
  for _ in range(150):
   log=remote(f"print(Path('{root}metric446.log').read_text()[-950:])")
   if 'Error' in log or any(t.startswith('done ') for t in log.splitlines()):break
   time.sleep(5)
  print(k,log);assert 'Error' not in log and any(t.startswith('done ') for t in log.splitlines());get(root+'p446.npz',f)
