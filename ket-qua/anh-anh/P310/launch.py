import time,subprocess as sp,sys,json
from pathlib import Path
j=sys.argv[1];d=Path('/kaggle/working/cls238d')/j
while int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[int(j)])<12000:time.sleep(4)
sp.check_call([sys.executable,'-Bu','-m','experiments.one_sketch.route310','prepare'],cwd=Path(__file__).resolve().parent)
print('precheck',flush=True)
sp.check_call([sys.executable,'-Bu','../check310.py',j])
checks=json.loads(Path('checks310.json').read_text())['route310'];assert all(z['tol'] for z in checks.values())
sp.check_call([sys.executable,'-Bu','../run310.py',j])




