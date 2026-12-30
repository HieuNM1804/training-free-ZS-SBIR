import sys,hashlib,time,json
from pathlib import Path as P
sys.path[:0]=['../../../.review','../P1052'];from kernel import SketchKernel
tag=sys.argv[1];assert tag.isalnum()
with SketchKernel() as k:
 print(k.run('''p=Path('/kaggle/working/'''+tag+'''');print(sys.platform,p.is_dir());print(sp.getoutput('nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv'))
for i in (1,2):
 d=p/f'split{i}';print((p/f'log{i}').read_text()[-630:]); print('audits',len(list((d/'proof').glob('*-exit.json'))));print(''.join(f.read_text()[-900:] for f in d.rglob('*.stderr') if 'Error' in f.read_text())[-1050:])
 if (d/'proof/result.json').exists():print((d/'proof/result.json').read_text())
 if (d/'done.json').exists():print((d/'done.json').read_text()[:790])'''))

