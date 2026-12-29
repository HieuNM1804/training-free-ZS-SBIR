from pathlib import Path
import hashlib,json,sys,subprocess as sp
from kernel import SketchKernel
print('local',Path.cwd(),sorted(f.name for f in Path('.').glob('p836*')))
k=SketchKernel()
try:
 state=k.call('get_kernel_info')['kernel'];print('live',state,len(k.snap()['cells']),k.note['dirty']);idle=not k.note['dirty'] and state['state']=='idle'
finally:k.api.close()
if not idle:sys.exit(0)
with SketchKernel() as k:
 r=json.loads(k.run("p=Path('/kaggle/working/abd630');f=p/'p836b.py';print(json.dumps([hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else '',[[(p/i/l).exists() for l in ['p.bin','ref.bin','p836b.log','p836b.npz']] for i in ['0','1']],[(p/i/'p836b.log').read_text()[-340:] if (p/i/'p836b.log').is_file() else '' for i in ['0','1']],sp.getoutput('nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv')]))"));print('remote',r)
if not all(x[0] and x[1]for x in r[1]):sys.exit('cache missing')
run=lambda *args:sp.run([sys.executable,'-Bu',*args],check=True)
if not r[0] and not any(x[2] or x[3]for x in r[1]):run('transfer.py','abd630','p836b','launch')
else:assert r[0]==hashlib.sha256(Path('p836b.py').read_bytes()).hexdigest()
run('fetch.py','p836b')
