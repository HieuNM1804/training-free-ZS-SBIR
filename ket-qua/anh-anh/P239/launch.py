import time,subprocess as sp,sys,json
from pathlib import Path
j=sys.argv[1];d=Path('/kaggle/working/cls238d')/j
print('waiting for 238',flush=True)
while not (d/'checks238.json').exists():
 if any(x in (d/'checklog').read_text() for x in ['Error','Traceback']):raise RuntimeError('238 check')
 time.sleep(8)
while int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[int(j)])<12000:time.sleep(4)
print('precheck',flush=True)
sp.check_call([sys.executable,'-Bu','../check239.py',j])
checks=json.loads(Path('checks239.json').read_text())['route239'];assert all(z['tol'] for z in checks.values())
sp.check_call([sys.executable,'-Bu','../run239.py',j])
