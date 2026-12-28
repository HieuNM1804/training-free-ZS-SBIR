from kernel import SketchKernel
from audit import *
import base64,tarfile
with SketchKernel() as k:
 print(k.run('import shutil;print(os.getpid(),shutil.disk_usage("/kaggle/working").free,[x.name for x in Path.cwd().iterdir()][:15])'))
 for j,name in [(308,'wrong308a'),(350,'residual350a'),(351,'recovery351a'),(468,'refine468a')]:
  d=A.parent/f'P{j}';p=d/(name+'.tgz');h=sha(p);print(name,len(p.read_bytes()),h[:12],str(h in (d/'manifest.json').read_text()))
  with tarfile.open(p)as tf:
   assert all(f.isfile() and f.name.endswith('.py') for f in tf.getmembers())
  print(k.run(f'''import io,tarfile
p=Path('/kaggle/working/{name}');assert not p.exists();b=base64.b64decode('{base64.b64encode(p.read_bytes()).decode()}');assert hashlib.sha256(b).hexdigest()=='{h}';p.mkdir()
with tarfile.open(fileobj=io.BytesIO(b))as t:t.extractall(p,filter='data')
for i in ['0','1']:
 (p/i).mkdir();(p/i/'locked.json').write_text('[90,48]')
print(p.name,len(list(p.rglob('*.py'))))'''))
 print(k.run('''p=Path('/kaggle/working/wrong308a')
for i in ('0','1'):
 d=p/i
 with (d/'log').open('xb') as out:
  pr=sp.Popen([sys.executable,'-Bu','../run308.py',i],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),start_new_session=True,stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT);print(i,pr.pid);(d/'pid').write_text(str(pr.pid))'''))
