"""Read only finished P1060 files from Kaggle and verify each compressed archive."""
import base64, hashlib, sys, zipfile, io, json
from pathlib import Path
sys.path[:0]=['../../../.review','../P1052']
from kernel import SketchKernel
name=sys.argv[1];assert name.isalnum()
net=sys.argv[2];assert net in ['b32','b16','l14']
remote='/kaggle/working/'+name+'/'+net
with SketchKernel() as k:
 assert k.run("print(sys.platform,Path('/kaggle/working/clip1059').is_dir())")=='linux True'
 for i in map(int,sys.argv[3:]):
  assert i in [1,2,3]
  path=f'{remote}/s{i}.zip'
  text=k.run(f'''import zipfile
p=Path('{remote}');d=p/'split{i}';zipname=Path('{path}')
if (d/'done.json').exists():
 with zipfile.ZipFile(zipname,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  z.write(p/'log{i}','log{i}')
  for f in sorted(d.rglob('*')):
   if not f.is_file() or f.suffix not in ['.npz','.json','.npy','.stderr']:continue
   if f.suffix=='.npz' and int(f.stem) not in (14179,12694,2130):continue
   z.write(f,f.relative_to(p).as_posix())
 b=zipname.read_bytes();print(len(b),hashlib.sha256(b).hexdigest())
else:print('pending')''')
  if text=='pending':print(i,text);continue
  n,h=text.split();n=int(n);print(i,n,h,flush=True)
  dest=Path(f'{name}-{net}-{i}.zip');part=dest.with_suffix('.part')
  if not dest.exists():
   for j in range(part.stat().st_size if part.is_file() else 0,n,48000):
    reply=k.run(f"print(base64.b64encode(Path('{path}').read_bytes()[{j}:{j+48000}]).decode())")
    chunk=base64.b64decode(reply,validate=True);assert len(chunk)==min(n-j,48000)
    with part.open('ab')as f:f.write(chunk)
   assert hashlib.sha256(part.read_bytes()).hexdigest()==h;part.rename(dest)
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==h
  with zipfile.ZipFile(dest)as z:assert z.testzip() is None
  print('verified',dest,flush=True)

