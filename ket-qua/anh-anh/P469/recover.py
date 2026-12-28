from kernel import SketchKernel
from audit import *
import base64
s='''import os,sys,json,time,subprocess as sp
from pathlib import Path
j=sys.argv[1];root=Path.cwd();orig=root/'wrong308a'/j;z=root/'residual350a';b=root/'recovery351a';r=root/'refine468a';pid=(orig/'pid').read_text()
for _ in range(200):
 if (orig/'encoded.json').exists():break
 if not Path('/proc',pid).exists():raise RuntimeError((orig/'log').read_text()[-550:])
 time.sleep(4)
assert (orig/'encoded.json').exists()
ref=json.loads((orig/'encoded.json').read_text());old=json.loads((z/j/'source.json').read_text());assert all(old[k]==ref[k] for k in ('names','n','psha','gallery','model','beta'))
print('gallery and model verified',flush=True)
(z/j/'done.json').write_text(json.dumps(old))
sp.check_call([sys.executable,'-Bu','-m','experiments.one_sketch.route350','prepare'],cwd=z)
for d,code in [(b,'run351.py'),(r,'run468.py')]:
 (d/f'frozen{j}.pt').symlink_to(z/f'frozen{j}.pt')
 sp.check_call([sys.executable,'-Bu','../'+code,j],cwd=d/j)
sp.check_call([sys.executable,'-Bu','factor469.py',j],cwd=r/j)
'''
(A/'resume.py').write_text(s,'utf8')
with SketchKernel() as k:
 def send(p,path):
  print(k.run(f'''p=Path({path!r});b=base64.b64decode('{base64.b64encode(p.read_bytes()).decode()}');assert hashlib.sha256(b).hexdigest()=='{sha(p)}';assert not p.exists() or p.read_bytes()==b;p.write_bytes(b);print(p,len(b))'''))
 send(A/'resume.py','resume469.py')
 for i in '01':
  send(A.parent/f'P350/residual350a/{i}/done.json',f'residual350a/{i}/source.json');send(A/'factor.py',f'refine468a/{i}/factor469.py')
  with __import__('io').BytesIO() as f:
   np.savez_compressed(f,tokens=np.concatenate([np.load(x)['tokens'][:,:1]for x in sorted((A.parent/f'P350/residual350a/{i}').glob('part*.npz'))]));(A/f'check{i}.npz').write_bytes(f.getvalue())
  send(A/f'check{i}.npz',f'residual350a/{i}/part00000.npz')
 print(k.run('''for i in '01':
 d=Path('refine468a',i)
 with (d/'factor469.log').open('xb')as out:
  pr=sp.Popen([sys.executable,'-Bu','resume469.py',i],env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),start_new_session=True,stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT);print(i,pr.pid);(d/'pid').write_text(str(pr.pid))'''))
