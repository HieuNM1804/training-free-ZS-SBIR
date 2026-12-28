from audit import *
from access import remote,get
import time,subprocess
for k in (0,1):
 root=f'/kaggle/working/full376a/{k}'
 for _ in range(210):
  x=remote(f"print((Path('{root}')/'encoded.json').exists(),(Path('{root}')/'log').read_text()[-420:])")
  if 'True ' in x or 'Error' in x: break
  time.sleep(12)
 print(k,x);assert 'True ' in x;get(root+'/encoded.json',A/f'encoded{k}.json')
for f in ['launch.py','fetch.py','report.py']:subprocess.run([sys.executable,'-Bu',str(A/f)],check=True)

