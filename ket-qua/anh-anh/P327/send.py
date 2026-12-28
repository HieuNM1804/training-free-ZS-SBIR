from split_source import sides
from access import *
A=Path(__file__).resolve().parent
s=(A/'rescue.py').read_text();compile(s,'rescue.py','exec')
import numpy as np
for k in range(2):
 z=np.load(A.parent/f'P291/source{k}.npz');src=z['src'];print('source',k,src.shape,int(src.min()),int((src<0).sum()),flush=True)
 assert src.ndim==1 and np.array_equal(z['y'],np.load(A.parent/f'P326/{k}.npz')['y'])
 side=sides(src,z['y']);buf=side.tobytes()
 print(remote(f"d=Path('/kaggle/working/wrong308a/{k}');assert (d/'factor326.npz').exists() and (d/'posterior_q.bin').exists() and Path('/kaggle/working/latent305a/frozen0.pt').exists();b=base64.b64decode('{base64.b64encode(buf).decode()}');assert hashlib.sha256(b).hexdigest()=='{sha(buf)}';print((d/'side327.bin').write_bytes(b))"))
print(remote(f'''s={s!r}
for d in Path('/kaggle/working/wrong308a').glob('[01]'):
 assert (d/'posterior_q.bin').exists()
 (d/'rescue327.py').write_text(s)
 with (d/'rescue327.log').open('wb') as f: print(d,sp.Popen([sys.executable,'-Bu','rescue327.py'],cwd=d,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=d.name,OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
for k,n in enumerate([14179,12694]):
 d=f'/kaggle/working/wrong308a/{k}/'
 for _ in range(500):
  log=remote(f"print(Path('{d}rescue327.log').read_text()[-650:])").strip()
  if log:break
  time.sleep(12)
 print(k,log,flush=True);assert str(n)==log
 get(d+'rescue327.npz',A/f'{k}.npz')


