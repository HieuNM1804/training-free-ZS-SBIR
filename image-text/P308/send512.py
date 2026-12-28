from access import *
A=Path(__file__).resolve().parent
code=(A/'effect512.py').read_bytes();compile(code,'effect512.py','exec')
print(remote(f'''d=Path('/kaggle/working/wrong308a'); p=d/'effect512.py'
bb=base64.b64decode('{base64.b64encode(code).decode()}');assert hashlib.sha256(bb).hexdigest()=='{sha(code)}'
p.write_bytes(bb)
for i in [0,1]:
 j=d/str(i)
 with (j/'effect512.log').open('wb') as f:
  pr=sp.Popen([sys.executable,'-Bu','-c',"from pathlib import Path;import sys,time,subprocess as sp\\nwhile not Path('encoded.json').exists():\\n if 'Error' in Path('log').read_text():raise RuntimeError('worker')\\n time.sleep(5)\\nsp.check_call([sys.executable,'-Bu','../effect512.py',sys.argv[1]])",str(i)],cwd=j,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
  print(pr.pid)'''))






