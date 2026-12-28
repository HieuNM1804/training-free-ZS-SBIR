from access import get,remote
from pathlib import Path
import time
A=Path(__file__).resolve().parent
for k in range(2):
 root=f'/kaggle/working/null441a/{k}/'
 for _ in range(30):
  s=remote(f"print(Path('{root}log').read_text()[-530:])");
  if 'completed' in s or 'Error' in s:break
  time.sleep(4)
 print(k,s);assert 'completed' in s
 if not (A/f'{k}.npz').exists():get(root+'support.npz',A/f'{k}.npz')
