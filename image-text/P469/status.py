from kernel import SketchKernel
from audit import *
import base64
with SketchKernel() as k:
 print(k.run('''print(sp.getoutput('nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv'))
for i in ('0','1'):
 p=Path('wrong308a')/i;print(i,(p/'log').read_text()[-325:],[(x.name,x.stat().st_size)for x in p.glob('*.bin')],Path('/proc',(p/'pid').read_text()).exists())'''))
