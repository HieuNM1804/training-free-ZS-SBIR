from pathlib import Path
from kernel import SketchKernel
import json,subprocess as sp,sys,time
old=json.loads(Path('../P829/cache836b.json').read_text())
for n in range(40):
 with SketchKernel()as k:
  r=json.loads(k.run("p=Path('/kaggle/working/abd630'); print(json.dumps([(i,(p/i/'encode.log').read_text()[-160:],json.loads((p/i/'cache.json').read_text()) if (p/i/'cache.json').is_file() else {},(p/'p860.py').exists())for i in ('0','1')]))"))
 print([(i,l[-60:])for i,l,c,exists in r],flush=True)
 if any('Error' in l for i,l,c,exists in r):raise ValueError(r)
 if all(c for i,l,c,exists in r):break
 time.sleep(38)
for i,log,c,exists in r:
 assert c and c['sha']==old[int(i)]['sha'] and all(c[a][0]==old[int(i)][a][0]for a in ['p','q','ref']),c
Path('cache.json').write_text(json.dumps([c for i,l,c,exists in r],indent=2))
if not exists:sp.run([sys.executable,'-Bu','transfer.py','abd630','p860','launch'],check=True)
sp.run([sys.executable,'-Bu','fetch.py','p860'],check=True)
