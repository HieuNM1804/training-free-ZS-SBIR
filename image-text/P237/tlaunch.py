from access import *
def deploy(key):
 files={}
 with tarfile.open(R/'cause236b.tgz')as t:
  for f in t.getnames():files[f]=t.extractfile(f).read()
 for f in ['teval.py','experiments/one_sketch/tworker.py']:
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
(rp/'choice.json').write_text('{(Path(__file__).parent/"choice.json").read_text()}')
gd=sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines();print(gd);assert min(map(int,gd))>12000
for j in [0,1]:
 d=rp/str(j);d.mkdir()
 with (d/'log').open('wb') as log:
  pr=sp.Popen([sys.executable,'-Bu','../teval.py',str(j)],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(j),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
 print(pr.pid)
'''
 print(remote(s))
if __name__=='__main__':
 deploy('sensitivity237t')


