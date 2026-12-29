from pathlib import Path
from kernel import *
import io,sys,tarfile
p=Path(__file__).resolve().parent;sha=lambda x:hashlib.sha256(x).hexdigest()
name=sys.argv[1];assert name.isalnum();q='/kaggle/working/'+name
with SketchKernel() as k:
 if len(sys.argv)==2:
  b=io.BytesIO()
  with tarfile.open(fileobj=b,mode='w:gz')as t:
   for f in [*p.rglob('*.py'),p/'expected.json']:
    if f.suffix=='.py':compile(f.read_bytes(),str(f),'exec')
    t.add(f,arcname=f.relative_to(p).as_posix())
  z=b.getvalue();(p/(name+'.tgz')).write_bytes(z)
  print(k.run(f"""import io,tarfile
p=Path('{q}');p.mkdir();b=base64.b64decode('{base64.b64encode(z).decode()}');assert hashlib.sha256(b).hexdigest()=='{sha(z)}'
with tarfile.open(fileobj=io.BytesIO(b))as t:t.extractall(p,filter='data')
for i in ['0','1']:
 d=p/i;d.mkdir()
 with (d/'encode.log').open('xb')as o:
  a=sp.Popen([sys.executable,'-Bu','../encode.py',i],stdin=sp.DEVNULL,stdout=o,stderr=sp.STDOUT,cwd=d,start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'));print(i,a.pid)
"""))
 else:
  print(k.run(f"""p=Path('{q}');print(json.dumps([[(f.name,f.read_text()[-490:])for f in (p/i).glob('*.log')]for i in ['0','1']]))"""))
