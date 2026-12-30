import sys, time, json, subprocess as sp
from pathlib import Path as P
sys.path[:0]=['../../../.review','../P1052']
from kernel import SketchKernel
jobs=[('l14',3),('b16',3),('b32',3),('b32',1),('b32',2)]
def check(tag):
 assert tag.isalnum()
 with SketchKernel() as k:
  s=k.run(f'''p=Path('/kaggle/working/{tag}');assert p.exists();r={{}}
for net,i in {jobs!r}:
 d=p/net/f'split{{i}}';log=p/net/f'log{{i}}'
 if not log.exists():continue
 text=log.read_text().strip();extra=''
 if 'Traceback' in text:extra=''.join(x.read_text()[-540:] for x in d.rglob('*.stderr') if x.stat().st_size)[-660:]
 r[net+str(i)]=[text[-660:] if 'Traceback' in text else text.splitlines()[-1:] or 'started',len(list((d/'proof').glob('*-exit.json'))),extra]
print(json.dumps([r,sp.getoutput('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader').splitlines()]))''')
 return json.loads(s)
if __name__=='__main__':
 tag=sys.argv[1]
 for j in range(100 if 'watch' in sys.argv else 1):
  a,b=check(tag);print(time.strftime('%H:%M:%S'),a,b,flush=True)
  if 'watch' not in sys.argv:break
  if 'Traceback' in str(a):raise RuntimeError('review error')
  for net,i in jobs:
   if a.get(net+str(i),[None])[0]==['complete'] and not P(f'{tag}-{net}-{i}.zip').exists():sp.run([sys.executable,'-Bu','fetch.py',tag,net,str(i)],check=True)
  if all(P(f'{tag}-{net}-{i}.zip').exists() for net,i in jobs):break
  time.sleep(58)
