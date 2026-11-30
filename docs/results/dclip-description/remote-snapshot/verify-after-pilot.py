from pathlib import Path
import time,subprocess,sys,os,json,zipfile,hashlib,shutil
p=Path('/kaggle/working/clip-rank/dclip-description-control')
while not all((p/(s+'.json')).exists() for s in ('sketchy_1','sketchy_2')):time.sleep(3)
subprocess.run([sys.executable,'-u',str(p/'verify.py')],check=True)
r=p.parent/'runtime-recovery'
for n in ('worker-0.json','worker-1.json','stage.json','recovery-complete.json'):
    if (r/n).exists():shutil.copy2(r/n,p/('recovery-'+n))
with zipfile.ZipFile(p/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(p.iterdir()):
        if f.is_file() and (f.suffix in ('.json','.py','.log') or (f.suffix=='.pt' and 'bank' not in f.name)):z.write(f,f.name)
raw=(p/'evidence.zip').read_bytes()
meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(p/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta),flush=True)
