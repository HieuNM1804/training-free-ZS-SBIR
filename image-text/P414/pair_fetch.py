import time
from audit import *
rows=[['split','measure','group','n','term','base','delta','lo','hi','won','C','up','down']]
for k in (0,1):
 f=A/f'pair{k}.npz'
 if not f.exists():
  from access import get,remote
  root=f'/kaggle/working/recovery351a/{k}/'
  for _ in range(30):
   log=remote(f"print(Path('{root}audit414.log').read_text()[-950:])")
   if 'done' in log or 'Error' in log:break
   time.sleep(5)
  print(k,log);assert 'done' in log;get(root+'audit414.npz',f)
