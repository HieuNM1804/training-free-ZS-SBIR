import sys,os,io,tarfile,hashlib,base64,json
from pathlib import Path as P
sys.path[:0]=['../../../.review','../P1052']
from kernel import SketchKernel
sha=lambda b:hashlib.sha256(b).hexdigest()
R=P('image');tag=sys.argv[1];assert tag.isalnum()
path='/kaggle/working/'+tag
files={}
for net in ('l14','b16','b32'):
 x={f.relative_to(R).as_posix():f.read_bytes() for f in [*R.rglob('*.py'),*R.glob('*.json')]}
 if net!='l14':
  for f in ('audit/launch.py','experiments/one_sketch/worker.py'):x[f]=(P(net)/P(f).name).read_bytes()
 x['lock92.json']=json.dumps({k:sha(x[k].replace(b'\r\n',b'\n')) for k in json.loads(x['lock92.json'])},sort_keys=True).encode()
 for name,b in x.items():
  if name.endswith('.py'):compile(b,name,'exec')
  files[net+'/image/'+name]=b
files['plan.md']=P('plan.md').read_bytes()
files['queue.py']=P('queue.py').read_bytes()
stream=io.BytesIO()
with tarfile.open(fileobj=stream,mode='w:gz') as f:
 for name,b in files.items():
  t=tarfile.TarInfo(name);t.size=len(b);f.addfile(t,io.BytesIO(b))
b=stream.getvalue();P(tag+'.tgz').write_bytes(b);print(len(b),sha(b));assert len(b)<75000
with SketchKernel() as k:
 assert k.run("print(sys.platform,Path('/kaggle/working/clip1059').is_dir())")=='linux True'
 print(k.run(f'''import io,tarfile
p=Path('{path}');p.mkdir();b=base64.b64decode('{base64.b64encode(b).decode()}');assert hashlib.sha256(b).hexdigest()=='{sha(b)}'
with tarfile.open(fileobj=io.BytesIO(b)) as t:t.extractall(p,filter='data')
for i in (0,1):
 with (p/f'queue{{i}}.log').open('xb') as log:
  w=sp.Popen([sys.executable,'-Bu','queue.py',str(i)],cwd=p,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True);print(i,w.pid)'''))
