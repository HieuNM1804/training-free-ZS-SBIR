from access import *
A=Path(__file__).resolve().parent
s=(A/'fact.py').read_text();compile(s,'fact.py','exec')
import numpy as np, io,base64,zlib,hashlib
for k in (0,1):
 h=np.load(A.parent/f'P301/{k}.npz')['h'];buf=io.BytesIO();np.save(buf,h.astype('<u2'));raw=buf.getvalue();b=base64.b64encode(zlib.compress(raw)).decode();dest=f'/kaggle/working/wrong308a/{k}/h346'
 for j in range(0,len(b),140000):
  mode='w' if j==0 else 'a';remote(f"with open('{dest}.b64','{mode}') as fd: fd.write({b[j:j+140000]!r})")
 remote(f"import zlib,base64,hashlib;data=zlib.decompress(base64.b64decode(Path('{dest}.b64').read_bytes()));assert hashlib.sha256(data).hexdigest()=='{hashlib.sha256(raw).hexdigest()}';Path('{dest}.npy').write_bytes(data)");print('uploaded',k,flush=True)
print(remote(f'''s={s!r}
for d in Path('/kaggle/working/wrong308a').glob('[01]'):
 assert (d/'posterior_q.bin').exists()
 (d/'factor346.py').write_text(s)
 with (d/'factor346.log').open('wb') as f: print(d,sp.Popen([sys.executable,'-Bu','factor346.py'],cwd=d,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=d.name,OMP_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True).pid)'''))
for k,n in enumerate([14179,12694]):
 d=f'/kaggle/working/wrong308a/{k}/'
 for _ in range(180):
  log=remote(f"print(Path('{d}factor346.log').read_text()[-650:])").strip()
  if log:break
  time.sleep(5)
 print(k,log,flush=True);assert str(n)==log
 get(d+'factor346.npz',A/f'{k}.npz')


