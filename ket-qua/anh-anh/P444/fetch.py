import time
from audit import *
rows=[['split','measure','group','n','term','base','delta','lo','hi','won','C','up','down']]
for k in (0,1):
 f=A/f'{k}.npz'
 if not f.exists():
  from access import get,remote
  root=f'/kaggle/working/full376a/{k}/'
  for _ in range(460):
   log=remote(f"print(Path('{root}factor444.log').read_text()[-950:])")
   if 'done' in log or 'Error' in log:break
   time.sleep(8)
  print(k,log);assert 'done' in log;get(root+'p444.npz',f)
