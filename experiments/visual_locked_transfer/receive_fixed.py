from freeze import *
D=D/'repair'
import time,base64
sys.path.insert(0,'.review');from kaggle_resume import submit,collect
started=read(D/'started.json');lock=read(D/'lock.json');assert sha((D/'lock.json').read_bytes())==started['lock']
keys=list(lock['inventory']['splits'])
def get(s):
 code=f'''def fetch117():
 import os,hashlib,base64,sys,subprocess,json
 from pathlib import Path
 assert os.getpid()=={started['kernel']} and [j.pid for j in jobs117r]=={started['pids']}
 root=Path('/kaggle/working/P117r')
 names={keys!r}
'''+''.join(' '+r+'\n' for r in s.splitlines())+'fetch117()'
 k=submit(code,'read117',timeout=30)
 for i in range(5):
  try:return json.loads(collect(k,wait=40))
  except (PermissionError,json.JSONDecodeError):time.sleep(.5)
 raise IOError(k)
def status():
 r=get('''rows=[]
for j,s in zip(jobs117r,names):
 d=root/s;rc=j.poll();f=d/'image/full';text=(d/'log').read_text()
 rows.append([s,j.pid,rc,(f/'summary.json').exists(),text[-1700:] if rc else text[-108:],(f/'worker.stderr').read_text()[-420:] if rc and (f/'worker.stderr').exists() else ''])
print(json.dumps(rows))''')
 with (D/'status.jsonl').open('a') as t: print(json.dumps([datetime.datetime.now().isoformat(),r]),file=t)
 print(r,flush=True);return r
if __name__=='__main__':status()

def download(s):
 d=D/s;d.mkdir(exist_ok=True);i=keys.index(s)
 for name in ['summary.json','audit.json','run.json','paired.npz']:
  dst=d/name
  src=f'''assert jobs117r[{i}].poll()==0
p=root/{s!r}/'image/full'
assert (p/'summary.json').exists()
b=(p/{name!r}).read_bytes()
'''
  if dst.exists():continue
  n,h=get(src+"print(json.dumps([len(b),hashlib.sha256(b).hexdigest()]))")
  buf=bytearray();size=85000
  for start in range(0,n,size):
   for attempt in range(4):
    try:
     piece=base64.b64decode(get(src+f'print(json.dumps(base64.b64encode(b[{start}:{start+size}]).decode()))'),validate=True)
     assert len(piece)==min(size,n-start);break
    except Exception:
     if attempt==3:raise
     time.sleep(1)
   buf.extend(piece)
  assert sha(buf)==h and len(buf)==n
  with dst.open('xb') as f:f.write(buf)
  print(s,name,n,h,flush=True)
 assert sha((d/'paired.npz').read_bytes())==read(d/'summary.json')['paired_sha256']

def watch():
 while True:
  r=status()
  for s,pid,rc,done,*_ in r:
   if rc==0 and done:download(s)
  if all(v[2]!=None for v in r):break
  time.sleep(28)
 assert all(v[2]==0 and v[3] for v in r)
