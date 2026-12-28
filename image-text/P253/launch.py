import time,subprocess as sp,sys,json
from pathlib import Path
j=sys.argv[1];d=Path('/kaggle/working/cls238d')/j
print('waiting for P252',flush=True)
while not (Path('/kaggle/working/mult252a')/j/'done.json').exists():time.sleep(8)
while int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[int(j)])<12000:time.sleep(4)
print('precheck',flush=True)
sp.check_call([sys.executable,'-Bu','../check253.py',j])
checks=json.loads(Path('checks253.json').read_text())['route253'];assert all(z['tol'] for z in checks.values())
sp.check_call([sys.executable,'-Bu','../run253.py',j])
