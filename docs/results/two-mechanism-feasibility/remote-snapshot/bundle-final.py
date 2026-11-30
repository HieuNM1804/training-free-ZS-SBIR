from pathlib import Path
import time,json,zipfile,hashlib,shutil
p=Path('/kaggle/working/clip-rank/two-mechanism-feasibility')
while not all((p/('verify-'+s+'.json')).exists() for s in ('sketchy_1','sketchy_2','tuberlin')):time.sleep(3)
r=p.parent/'tuberlin'
for n in ('stage.json','worker-0.json','worker-1.json','complete.json'):
    shutil.copy2(r/n,p/('tu-cache-'+n))
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file() and f.suffix in ('.py','.json')}
(p/'final-source-manifest.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(p/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(p.iterdir()):
        if f.is_file() and (f.suffix in ('.json','.py','.log') or (f.suffix=='.pt' and 'banks' not in f.name)):z.write(f,f.name)
raw=(p/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(p/'export-meta.json').write_text(json.dumps(meta));print(json.dumps(meta),flush=True)
