import sys,time,hashlib,base64,io,numpy as np,csv
from pathlib import Path as P
sys.path[:0]=['../../../.review','.'];from kernel import SketchKernel
src=P('selection.py').read_bytes();sha=lambda b:hashlib.sha256(b).hexdigest()
with SketchKernel()as k:
 print(k.run(f'''p=Path('/kaggle/working/ph1066a');assert p.is_dir();a=base64.b64decode('{base64.b64encode(src).decode()}');assert hashlib.sha256(a).hexdigest()=='{sha(src)}'
(p/'selection.py').write_bytes(a)
for i in (1,2):
 with (p/f'sel{{i}}.log').open('wb') as f:print(sp.Popen([sys.executable,'-Bu','selection.py',str(i)],cwd=p,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i-1),OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
 for i in (1,2):
  f=f'/kaggle/working/ph1066a/split{i}/selection.npz'
  for _ in range(16):
   s=k.run(f"p=Path('{f}'); print(str(p.stat().st_size)+' '+hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else (p.parent.parent/'sel{i}.log').read_text()[-500:] or 'pending')")
   if s!='pending':break
   time.sleep(3)
  print(s,flush=True);n,h=s.split();b=b''
  for j in range(0,int(n),48000):b+=base64.b64decode(k.run(f"print(base64.b64encode(Path('{f}').read_bytes()[{j}:{j+48000}]).decode())"),validate=True)
  assert sha(b)==h;P(f'select{i}.npz').write_bytes(b)
  a=np.load(io.BytesIO(b));x=a['auc'];y=a['y'];print('groups',i)
  for j in range(5):
   g=a['ap'][:,j]<.5;gap=x[:,:,0,3]-x[:,:,1,3];print(j,g.sum(),'all',round(gap[:,j].mean(),2),'self',round(gap[g,j].mean(),2),'fixhard',round(gap[a['ap'][:,0]<.5,j].mean(),2),'fixrival',round(gap[g,0].mean(),2))
