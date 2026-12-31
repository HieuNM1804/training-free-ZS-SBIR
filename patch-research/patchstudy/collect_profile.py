from send import R,run
import json,csv,time,base64,zlib,hashlib
src=(R/'profile_stats_core.py').read_text(encoding='utf-8-sig').split('for name,obj in ')[0]
cols={'about':'split N ties beatsFP gain10 FP best_patch FP_or_best sha256','rows':'split subset n feature best all_patches attention_first','maps':'split subset '+' '.join('r%dc%d'%(i//7+1,i%7+1) for i in range(49)),'tests':'split subset n feature winner other diff low high positive classes common_language'}
for i in range(12):
 s=run("from pathlib import Path as _pp\nprint(_pp('/content/fp80_b32/patchstudy/profile49.log').read_text()[-640:])",'Read status of per-patch diagnostics');print(s[-350:],flush=True)
 if 'DONE' in s:break
 if 'Traceback' in s or 'Error' in s:raise RuntimeError(s)
 time.sleep(15)
assert 'DONE' in s
src+="""
import base64,zlib
_blob=base64.b64encode(zlib.compress(json.dumps([about,rows,maps,tests],default=lambda v:v.item(),allow_nan=False).encode())).decode();print('DIAG',len(_blob),hashlib.sha256(_blob.encode()).hexdigest())
"""
from textwrap import indent
loader="import traceback\ntry:\n"+indent(src,'    ')+"\nexcept Exception:\n    print(traceback.format_exc()[-1000:])"
resp=run(loader,'Compute patch statistics and paired comparisons');print(resp[-1100:])
if 'DIAG ' not in resp:
 time.sleep(4)
 resp=run("print('counts', [len(globals().get(b,[])) for b in ['about','rows','maps','tests']]);print('DIAG',len(_blob),hashlib.sha256(_blob.encode()).hexdigest())",'Profile statistics status')
 print(resp)
length,sha=resp.split('DIAG ')[1].split();buf=''
for i in range(0,int(length),25000):buf+=run(f'print(_blob[{i}:{i+25000}])','Collect aggregate patch measurements').strip()
assert hashlib.sha256(buf.encode()).hexdigest()==sha
for name,data in zip(cols,json.loads(zlib.decompress(base64.b64decode(buf)))):
 with (R/f'profile_{name}.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(cols[name].split());w.writerows(data)
 for row in data:
  if name=='about' or (name=='rows' and row[1] in ['all','gain10']) or (name=='tests' and row[1]=='gain10top5'):
   print(*[round(v,4) if isinstance(v,float) else v for v in row])
