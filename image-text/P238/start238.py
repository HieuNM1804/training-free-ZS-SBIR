from access import *
def deploy(key):
 files={}
 with tarfile.open(R/'cause236b.tgz')as t:
  for f in t.getnames():files[f]=t.extractfile(f).read()
 for f in ['run238.py','experiments/one_sketch/route238.py','experiments/one_sketch/paths.py']:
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
gd=sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines();print(gd);assert min(map(int,gd))>12000
for j in [0,1]:
 d=rp/str(j);d.mkdir();(d/'locked.json').write_text('{params}')
 with (d/'log').open('wb') as log:
  pr=sp.Popen([sys.executable,'-Bu','../run238.py',str(j)],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(j),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
 print(pr.pid)
'''
 print(remote(s))
if __name__=='__main__':
 d=Path(__file__).resolve().parent
 r=d.parent/'P237'/'summary.json'
 for step in range(130):
  if r.exists():break
  time.sleep(5)
 cfg=json.loads(r.read_text());m=[cfg[h+'_beta']for h in ['dot','cos']];assert [a['K']for a in m]==[32875,256]
 params=[a['beta_alpha'][0]for a in m];(d/'locked.json').write_text(json.dumps(params));print(params,flush=True)
 key=sys.argv[1];deploy(key)
 from pull import pull
 pull(key)

