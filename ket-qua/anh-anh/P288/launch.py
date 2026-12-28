import subprocess as sp,sys,time
from pathlib import Path
k=sys.argv[1]
while True:
 f=Path('/kaggle/working/cap287a')/k
 if (f/'done.json').exists() or 'Error' in (f/'log').read_text():break
 time.sleep(6)
sp.check_call([sys.executable,'-Bu','../run288.py',k])
