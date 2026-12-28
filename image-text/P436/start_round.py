from access import *
A=Path(__file__).resolve().parent
src=(A/'rounding.py').read_bytes();compile(src,'rounding.py','exec')
for k in (0,1):
 print(remote(f'''d=Path('/kaggle/working/recovery351a/{k}'); x=base64.b64decode('{base64.b64encode(src).decode()}');assert hashlib.sha256(x).hexdigest()=='{sha(src)}';(d/'round436.py').write_bytes(x)
with (d/'round436.log').open('wb') as out:
 pr=sp.Popen([sys.executable,'-Bu','round436.py','{k}'],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES='{k}',OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT,start_new_session=True);print(pr.pid)'''))
