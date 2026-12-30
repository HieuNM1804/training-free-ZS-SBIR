from kernel import *
from pathlib import Path as P
import io,tarfile
p=P('../P630');b=io.BytesIO()
init='''from experiments.one_sketch.evaluate import INPUT, data
from pathlib import Path
import numpy as np,json,sys,hashlib,subprocess as sp
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;meta=json.loads((root/'expected.json').read_text())[k]
cs=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])
def get(z,key):
 paths=sorted(map(Path,data.collect_paths(INPUT,cs,z)[0]));assert hashlib.sha256(chr(10).join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta[key];return np.array([cs.index(f.parent.name)for f in paths])
np.savez_compressed('labels.npz',p=get('photo','psha'),q=get('sketch','qsha')[meta['idx']]);Path('cache.json').write_text(json.dumps({'N':meta['n']}));sp.run([sys.executable,'-Bu','../p871.py',str(k)],check=True)
'''
P('init924.py').write_text(init)
with tarfile.open(fileobj=b,mode='w:gz')as t:
 for f in [*p.glob('experiments/**/*.py'),*p.glob('tf_sbir/**/*.py'),p/'expected.json']:t.add(f,arcname=f.relative_to(p).as_posix())
 for f in (P('init924.py'),P('../P871/p871.py')):t.add(f,arcname=f.name)
z=b.getvalue();print(len(z))
with SketchKernel()as k:
 print(k.run("print(sys.platform,Path('/kaggle/working').is_dir(),Path('/kaggle/input/datasets').is_dir())"))
 print(k.run(f'''import io,tarfile
p=Path('/kaggle/working/abd630');assert sys.platform=='linux' and not p.exists();b=base64.b64decode('{base64.b64encode(z).decode()}');assert hashlib.sha256(b).hexdigest()=='{hashlib.sha256(z).hexdigest()}';p.mkdir()
with tarfile.open(fileobj=io.BytesIO(b))as t:t.extractall(p,filter='data')
for i in ['0','1']:
 d=p/i;d.mkdir()
 with (d/'bank.log').open('xb')as o:
  a=sp.Popen([sys.executable,'-Bu','-m','experiments.one_sketch.abd','prepare'],stdin=sp.DEVNULL,stdout=o,stderr=sp.STDOUT,cwd=p,start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'));print('bank',i,a.pid)
 with (d/'init.log').open('xb')as o:
  a=sp.Popen([sys.executable,'-Bu','../init924.py',i],stdin=sp.DEVNULL,stdout=o,stderr=sp.STDOUT,cwd=d,start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'));print(i,a.pid)
'''))
