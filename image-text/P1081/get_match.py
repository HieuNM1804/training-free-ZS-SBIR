import sys,time,hashlib,base64,io,numpy as np,csv
from pathlib import Path as P
sys.path[:0]=['../../../.review','.'];from kernel import SketchKernel
src=P('matched1081.py').read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest()
with SketchKernel()as k:
 print(k.run(f'''p=Path('/kaggle/working/ph1066a');assert p.is_dir();a=base64.b64decode('{base64.b64encode(src).decode()}');assert hashlib.sha256(a).hexdigest()=='{sha(src)}'
(p/'matched1081.py').write_bytes(a)
for i in (1,2):
 with (p/f'matchlog1081_{{i}}.log').open('wb') as f:print(sp.Popen([sys.executable,'-Bu','matched1081.py',str(i)],cwd=p,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i-1),OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
 for i in (1,2):
  f=f'/kaggle/working/ph1066a/split{i}/matched1081.npz'
  for _ in range(16):
   s=k.run(f"p=Path('{f}'); print(str(p.stat().st_size)+' '+hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else (p.parent.parent/'matchlog1081_{i}.log').read_text()[-500:] or 'pending')")
   if s!='pending':break
   time.sleep(3)
  print(s,flush=True);n,h=s.split();b=b''
  tmp=P(f'matched{i}.part');b=tmp.read_bytes() if tmp.is_file() else b''
  for j in range(len(b),int(n),48000):
   v=base64.b64decode(k.run(f"print(base64.b64encode(Path('{f}').read_bytes()[{j}:{j+48000}]).decode())"),validate=True);assert len(v)==min(48000,int(n)-j)
   with tmp.open('ab') as o:o.write(v)
   b+=v
  assert sha(b)==h;tmp.rename(f'matched{i}.npz')
