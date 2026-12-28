import time,subprocess as sp,sys,json
from pathlib import Path
j=sys.argv[1];d=Path('/kaggle/working/cls238d')/j
print('waiting for P257',flush=True)
while not (Path('/kaggle/working/exclusive257a')/j/'done.json').exists():time.sleep(8)
while int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[int(j)])<12000:time.sleep(4)
print('precheck',flush=True)
sp.check_call([sys.executable,'-Bu','../check258.py',j])
checks=json.loads(Path('checks258.json').read_text())['route258'];assert all(z['tol'] for z in checks.values())
sp.check_call([sys.executable,'-Bu','../run258.py',j])
