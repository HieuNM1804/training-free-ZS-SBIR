"""Stage attached TU-Berlin evaluation files without changing source data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,shutil,time
P=Path('/kaggle/working/clip-rank');O=P/'tuberlin';O.mkdir(exist_ok=True)
source=Path('/kaggle/input/datasets/b20dccn616nguynhutun/tuberlin')
classes=json.loads((P/'sketchy/classes.json').read_text())['tuberlin']
start=time.time();files=[];counts={}
for role in ('photo','sketch'):
    paths=sorted(f for c in classes for f in (source/role/c).iterdir() if f.is_file())
    counts[role]=len(paths);files.extend(paths)
    assert len({f.parent.name for f in paths})==30
for f in files:(O/'input'/f.relative_to(source)).parent.mkdir(parents=True,exist_ok=True)
def copy(f):
    target=O/'input'/f.relative_to(source)
    shutil.copyfile(f,target)
    assert target.stat().st_size==f.stat().st_size
    return target.stat().st_size
size=0
with ThreadPoolExecutor(max_workers=16) as pool:
    for i,n in enumerate(pool.map(copy,files)):
        size+=n
        if i%4000==0:print(i,len(files),round(time.time()-start,1),flush=True)
report=dict(files=len(files),counts=counts,bytes=size,seconds=time.time()-start,source=str(source))
(O/'stage.json').write_text(json.dumps(report,indent=2));print('DONE',json.dumps(report),flush=True)
