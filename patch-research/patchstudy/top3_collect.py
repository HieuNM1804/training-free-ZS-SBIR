from send import R,run
import csv,hashlib,base64,zlib,time,json
refs=list(csv.DictReader((R/'profile_about.csv').open()))
core=(R/'top3_stats_core.py').read_text(encoding='utf-8-sig')
code='refs='+repr(refs)+'\n'+core+'''
import json,zlib,base64
_top3out=base64.b64encode(zlib.compress(json.dumps([analyze(Path('/content/fp80_b32/patchstudy')/('profile49_'+r['split']+'.npz'),r) for r in refs],allow_nan=False).encode())).decode()
print('HASH3',len(_top3out),hashlib.sha256(_top3out.encode()).hexdigest())'''
import sys
probe="print('HASH3',len(_top3out),hashlib.sha256(_top3out.encode()).hexdigest()) if '_top3out' in globals() else print('missing')"
def read(cmd,title):
 for _ in range(15):
  try:return run(cmd,title)
  except AssertionError as e:
   if 'busy' not in str(e):raise
   time.sleep(3)
 raise TimeoutError(title)
msg=read(probe,'Check top three statistics') if '--resume' in sys.argv else read(code,'Calculate top three characteristics')
if 'HASH3' not in msg:msg=read(probe,'Check top three statistics')
assert 'HASH3' in msg,msg[:180]
n,sha=msg.split('HASH3')[1].split();buf=''
for i in range(0,int(n),24000):buf+=read(f'print(_top3out[{i}:{i+24000}])','Retrieve aggregate top 3 results').strip()
assert hashlib.sha256(buf.encode()).hexdigest()==sha
data=json.loads(zlib.decompress(base64.b64decode(buf)));assert len(data)==2
for i,(key,cols) in enumerate([('scores','split subset n fp top3 delta beats_fp all_beat_fp ties3'),('desc','split subset feature top3 rest next3 precision first second third'),('means','split subset feature top3 rest next3 first second third'),('pairs','split feature auc lo hi positive classes')]):
 rows=data[0][i]+data[1][i]
 with (R/('top3_'+key+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
 for row in rows:
  if key in ['scores','pairs'] or row[1]=='all':print(key,*[round(v,5) if isinstance(v,float) else v for v in row])
