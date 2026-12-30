import sys,io,json,tarfile,hashlib,base64,time
from pathlib import Path as P
sys.path[:0]=['../../../.review','../P1052']
from kernel import SketchKernel
sha=lambda b:hashlib.sha256(b).hexdigest()
R=P('image');tag=sys.argv[2];assert tag.isalnum()
path='/kaggle/working/'+tag
with SketchKernel() as k:
 assert k.run("print(sys.platform,Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').is_dir())")=='linux True'
 if sys.argv[1]=='launch':
  lock=R/'lock92.json';d=json.loads(lock.read_bytes());lock.write_text(json.dumps({n:sha((R/n).read_bytes().replace(b'\r\n',b'\n'))for n in d},sort_keys=True))
  stream=io.BytesIO()
  with tarfile.open(fileobj=stream,mode='w:gz')as f:
   for p in [P('plan.md'),*sorted(R.rglob('*.py')),*sorted(R.glob('*.json'))]:
    if p.suffix=='.py':compile(p.read_bytes(),str(p),'exec')
    f.add(p,arcname=p.as_posix())
  b=stream.getvalue();P(tag+'.tgz').write_bytes(b);print(len(b),sha(b));assert len(b)<75000
  print(k.run(f'''import io,tarfile
p=Path('{path}');p.mkdir();b=base64.b64decode('{base64.b64encode(b).decode()}');assert hashlib.sha256(b).hexdigest()=='{sha(b)}'
with tarfile.open(fileobj=io.BytesIO(b)) as t:t.extractall(p,filter='data')
for i in [1,2]:
 with (p/f'log{{i}}').open('xb') as log:
  w=sp.Popen([sys.executable,'-Bu','image/run.py',str(i)],cwd=p,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i-1),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True);print(i,w.pid)'''))
 else:
  print(k.run(f'''p=Path('{path}')
for i in [1,2]:
 d=p/f'split{{i}}';print((p/f'log{{i}}').read_text()[-820:]); print([f.name for f in (d/'proof').glob('*-exit.json')]);print(''.join(f.read_text()[-1200:]for f in d.rglob('*.stderr') if f.stat().st_size)[-1700:])
print(sp.getoutput('nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv'))'''))
