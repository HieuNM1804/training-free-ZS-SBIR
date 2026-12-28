from kernel import SketchKernel
from audit import *
with SketchKernel() as k:
 print(k.run('''print(sp.getoutput('nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv'))
for j in ('0','1'):
 d=Path('pairs472a')/j;p=(d/'pid').read_text();print(j,p,Path('/proc',p).exists(),(d/'log').read_text()[-560:]);print([(a.name,a.stat().st_size) for a in d.iterdir()]);print([(a.name,a.stat().st_size) for a in (Path('wrong308a')/j).glob('*.npz')])'''))
for s in (0,1):
 d=A.parent/f'P350/residual350a/{s}';f=next(d.glob('part*.npz'));a=np.load(f);print(a['tokens'].shape,a['tokens'].dtype);print(np.load(A.parent/f'P351/{s}.npz').files)
