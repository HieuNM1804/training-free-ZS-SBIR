import sys
sys.path.insert(0,'../../.review')
import kaggle_resume as kr
from pathlib import Path
import hashlib,base64,zipfile,io,sys
cmd="""import time,json,zipfile,io,base64,hashlib
print('path',sq_home.name,'exit',sq_proc.poll())
for sq_path in [sq_home/'log',sq_home/'out/worker.stderr']:
 if sq_path.is_file():print(sq_path.name,sq_path.read_text()[-980:])
print([(a.name,a.stat().st_size) for a in (sq_home/'out').glob('*')])
if sq_proc.poll() is None:
 import psutil
 sq_jobs=[psutil.Process(sq_proc.pid),*psutil.Process(sq_proc.pid).children()]
 print([(x.name(),x.status(),x.cpu_times().user,x.io_counters().write_chars) for x in sq_jobs]);print(sqtorch.cuda.mem_get_info())
if (sq_home/'out/summary.json').exists():
 sq_data=json.loads((sq_home/'out/summary.json').read_text());print({m:[round(z,5) for z in r['means'].values()] for m,r in sq_data.get('results',{}).items()})
if sq_proc.poll()!=None:
 sq_buf=io.BytesIO()
 with zipfile.ZipFile(sq_buf,'w',zipfile.ZIP_DEFLATED) as sq_z:
  for f in [sq_home/'log',*list((sq_home/'out').glob('*'))]:sq_z.write(f,f.name)
 sq_raw=sq_buf.getvalue();print('FILENAME',sq_home.name,len(sq_raw),hashlib.sha256(sq_raw).hexdigest())
"""
res=kr.collect(kr.submit(cmd,'sq_report'),wait=25);print(res)
if 'FILENAME' in res:
 name,sz,sha=res.split('FILENAME')[-1].strip().split();loc=Path('docs/results/one-sketch')/name;loc.mkdir(exist_ok=True)
 buf=bytearray()
 for i in range(0,int(sz),45000):
  line=kr.collect(kr.submit(f'print(base64.b64encode(sq_raw[{i}:{i+45000}]).decode())','sq_data'),wait=20);buf.extend(base64.b64decode(line))
 assert hashlib.sha256(buf).hexdigest()==sha
 with zipfile.ZipFile(io.BytesIO(buf)) as z:
  for n in z.namelist():
   assert Path(n).name==n
   (loc/n).write_bytes(z.read(n))
 print('verified',sha)
