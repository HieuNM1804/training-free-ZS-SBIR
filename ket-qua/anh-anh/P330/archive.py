from pathlib import Path
import json,hashlib,shutil
r=Path('ket-qua/anh-anh')
def save(i,slug,note):
 s=r/f'P{i}';n='sketch-'+slug;d=Path('.method-worktrees')/n/'experiments'/n.replace('-','_');assert (d.parent.parent/'.git').exists();d.mkdir(parents=True,exist_ok=True)
 (s/'README.md').write_text(f'# P{i} · '+slug+'\n\n'+note+'\n\nExt-1 / Ext-2. Xem plan.md và các bảng CSV. Dữ liệu gốc lưu tại '+s.as_posix()+'.\n','utf8');m={}
 for f in s.iterdir():
  if not f.is_file() or f.name=='manifest.json':continue
  m[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
  if f.suffix in ['.py','.md','.csv']:
   if f.suffix=='.py':compile(f.read_bytes(),str(f),'exec')
   shutil.copyfile(f,d/f.name);assert f.read_bytes()==(d/f.name).read_bytes()
 for k in [s,d]:(k/'manifest.json').write_text(json.dumps(dict(seed=42,branch='research/'+n,archive=str(s),sha256=m),indent=2))
 print(i,len(m))
