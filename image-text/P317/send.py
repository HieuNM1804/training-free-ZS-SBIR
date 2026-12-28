from access import *
A=Path(__file__).resolve().parent
code=(A/'bound.py').read_bytes();compile(code,'candres317.py','exec')
import numpy as np
for k in (0,1):
 d=A.parent/'P310/null310a'/str(k);idx=json.loads((d/'done.json').read_text())['indices'];h=np.vstack([np.load(f)['tokens'] for f in sorted(d.glob('part*.npz'))]).reshape(len(idx),6,32)[:,1];bb=io.BytesIO();np.savez_compressed(bb,h=h.astype('u2'),idx=np.array(idx));b=bb.getvalue()
 remote(f"a=base64.b64decode('{base64.b64encode(b).decode()}');assert hashlib.sha256(a).hexdigest()=='{sha(b)}';Path('/kaggle/working/wrong308a/{k}/cand317.npz').write_bytes(a)")
print(remote(f'''d=Path('/kaggle/working/wrong308a'); p=d/'candres317.py'
bb=base64.b64decode('{base64.b64encode(code).decode()}');assert hashlib.sha256(bb).hexdigest()=='{sha(code)}'
p.write_bytes(bb)
for i in [0,1]:
 j=d/str(i)
 with (j/'candres317.log').open('wb') as f:
  pr=sp.Popen([sys.executable,'-Bu','-c',"from pathlib import Path;import sys,time,subprocess as sp\\nwhile not Path('encoded.json').exists():\\n if 'Error' in Path('log').read_text():raise RuntimeError('worker')\\n time.sleep(5)\\nsp.check_call([sys.executable,'-Bu','../candres317.py',sys.argv[1]])",str(i)],cwd=j,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
  print(pr.pid)'''))






