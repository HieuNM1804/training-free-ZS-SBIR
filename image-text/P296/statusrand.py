from access import remote
from pathlib import Path
import sys,time
for _ in range(int(sys.argv[1])):
 s=remote('''for j in (0,1):
  d=Path('/kaggle/working/rank288a')/str(j);print(j,(d/'rand296.log').read_text()[-600:])''');print(s,flush=True)
 if s.count('done')>=2 or 'Error' in s or 'Traceback' in s:break
 if int(sys.argv[1])>1:time.sleep(35)

