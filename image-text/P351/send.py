from access import *
import numpy as np
A=Path(__file__).resolve().parent
src=(A/'probe.py').read_bytes();compile(src,'probe.py','exec')
for k in (0,1):
 e=np.load(A.parent/f'P295/eval{k}.npz');b=io.BytesIO();np.savez_compressed(b,q=e['q'],w=e['w']);data=b.getvalue()
 print(remote(f'''directory=Path('/kaggle/working/recovery351a/{k}')
assert (directory/'encoded.json').exists()
for fn,payload,digest in [('probe.py','{base64.b64encode(src).decode()}','{sha(src)}'),('classes.npz','{base64.b64encode(data).decode()}','{sha(data)}')]:
 x=base64.b64decode(payload);assert hashlib.sha256(x).hexdigest()==digest;(directory/fn).write_bytes(x)
with (directory/'probe.log').open('wb') as out:
 proc=sp.Popen([sys.executable,'-Bu','probe.py','{k}'],cwd=directory,env=dict(os.environ,CUDA_VISIBLE_DEVICES='{k}',OMP_NUM_THREADS='1'),stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True);print(proc.pid)'''))
for k in (0,1):
 d=f'/kaggle/working/recovery351a/{k}/'
 for _ in range(30):
  log=remote(f"print(Path('{d}probe.log').read_text()[-1000:])")
  if 'done' in log or 'Error' in log:break
  time.sleep(3)
 print(k,log);assert 'done' in log
 get(d+'null351.npz',A/f'{k}.npz');get(d+'encoded.json',A/f'encoded{k}.json')
