import time
from audit import *
rows=[['split','measure','group','n','term','base','delta','lo','hi','won','C','up','down']]
for k in (0,1):
 f=A/f'rank{k}.npz'
 if not f.exists():
  from access import get,remote
  root=f'/kaggle/working/recovery351a/{k}/'
  for _ in range(150):
   log=remote(f"print(Path('{root}factor456r.log').read_text()[-950:])")
   if 'done' in log or 'Error' in log:break
   time.sleep(5)
  print(k,log);assert 'done' in log;get(root+'p456r.npz',f)
