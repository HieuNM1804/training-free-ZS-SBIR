import time
from audit import *
rows=[['split','measure','group','n','term','base','delta','lo','hi','won','C','up','down']]
for k in (0,1):
 f=A/f'{k}.npz'
 if not f.exists():
  from access import get,remote
  root=f'/kaggle/working/recovery351a/{k}/'
  for _ in range(160):
   log=remote(f"print(Path('{root}partner438.log').read_text()[-950:])")
   if 'done' in log or 'Error' in log:break
   time.sleep(8)
  print(k,log);assert 'done' in log;get(root+'partner438.npz',f)
