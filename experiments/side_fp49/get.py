from pathlib import Path
import sys,json,hashlib,base64,time,io,tarfile
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
D=Path('ket-qua/side-fp49-b1-z')
sha=lambda b:hashlib.sha256(b).hexdigest()
def fetch(s):return json.loads(collect(submit(s,'side49bz_fetch')))
for _ in range(90):
 rows=fetch('''def side49status():
 from pathlib import Path
 import json
 r=[]
 for i,p in enumerate(side49jobs):
  d=Path('/kaggle/working/side49bz')/str(i)
  def tail(k):return (d/k).read_text()[-520:] if (d/k).exists() else ''
  r.append([p.poll(),tail('run.log'),tail('full/worker.stderr')])
 print(json.dumps(r))
side49status()''');print([(r[0],r[1][-34:],r[2][-70:]) for r in rows],flush=True)
 if any(x[0] not in (0,None) for x in rows):print(rows);sys.exit(1)
 if all(x[0]==0 for x in rows):break
 time.sleep(45)
else:raise TimeoutError()
meta=fetch('''def side49archive():
 import tarfile,io,hashlib,json
 from pathlib import Path
 b=io.BytesIO()
 with tarfile.open(fileobj=b,mode='w:gz') as t:
  for i in range(2):
   d=Path('/kaggle/working/side49bz')/str(i)
   for k in ('run.log','full/paired.npz','full/summary.json','full/audit.json','full/run.json','full/worker.stderr','full/first.json'):
    t.add(d/k,arcname=str(i)+'/'+Path(k).name)
 v=b.getvalue()
 print(json.dumps([len(v),hashlib.sha256(v).hexdigest()]));return v
side49bundle=side49archive()''')
print(meta,flush=True)
raw=b''.join(base64.b64decode(fetch(f"print(__import__('json').dumps(__import__('base64').b64encode(side49bundle[{i}:{i+64000}]).decode()))")) for i in range(0,meta[0],64000))
assert sha(raw)==meta[1]
(D/'paired.tgz').write_bytes(raw)
with tarfile.open(fileobj=io.BytesIO(raw)) as t:t.extractall(D,filter='data')
print('verified',meta)
