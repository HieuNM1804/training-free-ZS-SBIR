"""Stage attached files concurrently to remove network-mount stalls; no inference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, shutil, time, os
P=Path('/kaggle/working/clip-rank')
source=Path('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy')
target=P/'sketchy/staged-input'
classes=json.loads((P/'sketchy/classes.json').read_text())
union=sorted(set(classes['sketchy_1']+classes['sketchy_2']))
start=time.time()
paths=[]
for role in ('photo','sketch'):
    for name in union:
        (target/role/name).mkdir(parents=True,exist_ok=True)
        paths.extend(p for p in (source/role/name).iterdir() if p.is_file())
def copy(p):
    out=target/p.relative_to(source)
    shutil.copyfile(p,out)
    n=out.stat().st_size
    assert n==p.stat().st_size
    return n
size=0
with ThreadPoolExecutor(max_workers=32) as pool:
    for i,n in enumerate(pool.map(copy,paths)):
        size+=n
        if i%4000==0:print(i,len(paths),round(time.time()-start,1),size,flush=True)
link=P/'sketchy/input';assert link.is_symlink() and link.resolve()==source
replacement=P/'sketchy/input-staged-link';replacement.symlink_to(target,target_is_directory=True)
os.replace(replacement,link)
result=dict(files=len(paths),bytes=size,seconds=time.time()-start,source=str(source),staged=str(target))
(P/'runtime-recovery/staging.json').write_text(json.dumps(result,indent=2))
print('DONE',json.dumps(result),flush=True)
