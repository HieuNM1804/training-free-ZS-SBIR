import sys,time,hashlib,base64,io,numpy as np,csv
from pathlib import Path as P
sys.path[:0]=['../../../.review','.'];from kernel import SketchKernel
src=P('words1079.py').read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest()
with SketchKernel()as k:
 print(k.run(f'''p=Path('/kaggle/working/ph1066a');assert p.is_dir();a=base64.b64decode('{base64.b64encode(src).decode()}');assert hashlib.sha256(a).hexdigest()=='{sha(src)}'
(p/'words1079.py').write_bytes(a)
for i in (1,2):
 with (p/f'log1079_{{i}}.log').open('wb') as f:print(sp.Popen([sys.executable,'-Bu','words1079.py',str(i)],cwd=p,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i-1),OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
 for i in (1,2):
  f=f'/kaggle/working/ph1066a/split{i}/words1079.npz'
  for _ in range(16):
   s=k.run(f"p=Path('{f}'); print(str(p.stat().st_size)+' '+hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else (p.parent.parent/'log1079_{i}.log').read_text()[-500:] or 'pending')")
   if s!='pending':break
   time.sleep(3)
  print(s,flush=True);n,h=s.split();b=b''
  for j in range(0,int(n),48000):b+=base64.b64decode(k.run(f"print(base64.b64encode(Path('{f}').read_bytes()[{j}:{j+48000}]).decode())"),validate=True)
  assert sha(b)==h;P(f'words{i}.npz').write_bytes(b)
