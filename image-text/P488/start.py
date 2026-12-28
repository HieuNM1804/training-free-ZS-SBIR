from pathlib import Path
from kernel import SketchKernel
import hashlib,tarfile,io,sys,base64,json
sha=lambda b:hashlib.sha256(b).hexdigest()
R=Path(__file__).parent
assert all(sha((R/f).read_bytes())==h for f,h in json.loads((R/'locked.json').read_text()).items())
def deploy(key):
 assert key.isalnum()
 files={}
 with tarfile.open(R.parent/'P457/relay457a.tgz')as t:
  for f in t.getnames():files[f.replace('457','488')]=t.extractfile(f).read()
 for f in ['factor.py','run488.py','experiments/one_sketch/route488.py','experiments/one_sketch/paths.py']:
  files[f]=(Path(__file__).parent/Path(f).name).read_bytes()
 b=io.BytesIO()
 with tarfile.open(fileobj=b,mode='w:gz')as t:
  for x,data in files.items():
   compile(data,x,'exec');i=tarfile.TarInfo(x);i.size=len(data);t.addfile(i,io.BytesIO(data))
 p=b.getvalue();(Path(__file__).parent/(key+'.tgz')).write_bytes(p)
 s=f'''import tarfile,io
rp=Path('/kaggle/working/{key}');rp.mkdir()
bb=base64.b64decode('{base64.b64encode(p).decode()}');assert hashlib.sha256(bb).hexdigest()=='{sha(p)}'
with tarfile.open(fileobj=io.BytesIO(bb)) as ar: ar.extractall(rp,filter='data')
for j in [1,0]:
 (rp/f'frozen{{j}}.pt').symlink_to(rp.parent/'residual350a'/f'frozen{{j}}.pt')
 d=rp/str(j);d.mkdir();(d/'locked.json').write_text('[90,48]')
 with (d/'log').open('wb') as log:
  pr=sp.Popen([sys.executable,'-Bu','../run488.py',str(j)],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(j),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
 (d/'pid').write_text(str(pr.pid));print(pr.pid)
'''
 with SketchKernel() as k:print(k.run(s))
if __name__=='__main__':
 key=sys.argv[1];deploy(key)
