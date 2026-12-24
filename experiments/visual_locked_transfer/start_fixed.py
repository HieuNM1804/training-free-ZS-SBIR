from freeze import *
D=D/'repair'
import base64
sys.path.insert(0,'.review');from kaggle_resume import submit,collect
b=(D/'sealed.tgz').read_bytes();h=sha((D/'lock.json').read_bytes());assert not (D/'start.key').exists()
code=f'''def run117(raw):
 import hashlib,sys,io,tarfile,json,os,subprocess as sp
 from pathlib import Path
 assert hashlib.sha256(raw).hexdigest()=={sha(b)!r}
 assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 root=Path('/kaggle/working/P117r');root.mkdir(); jobs=[]
 for i,s in enumerate(['sketchy_2','tuberlin']):
  d=root/s
  with tarfile.open(fileobj=io.BytesIO(raw)) as t:t.extractall(d,filter='data')
  assert hashlib.sha256((d/'lock.json').read_bytes()).hexdigest()=={h!r}
  with (d/'log').open('xb') as f:
   jobs.append(sp.Popen([sys.executable,'-Bu','verify.py',{h!r}],cwd=d,env=dict(os.environ,P117_SPLIT=s,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True))
 print(json.dumps(dict(pids=[j.pid for j in jobs],kernel=os.getpid(),lock={h!r})))
 return jobs
import base64
jobs117r=run117(base64.b64decode({base64.b64encode(b)!r}))'''
compile(code,'P117start','exec')
key=submit(code,'sealed117',timeout=40);(D/'start.key').write_text(key)
result=json.loads(collect(key,wait=55));assert result['lock']==h
print(result);(D/'started.json').write_text(json.dumps(result,indent=2))
