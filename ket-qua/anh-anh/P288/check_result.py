from access import *
A=Path(__file__).resolve().parent
for i in range(24):
 d=remote('''for k in ('0','1'):
 p=Path('/kaggle/working/rank288a')/k;print(k,(p/'log').read_text()[-145:],(p/'eval.log').read_text()[-435:],'complete' if (p/'done.json').exists() else 'waiting')''');print(time.ctime(),d,flush=True)
 if 'Error' in d or d.count('complete')==2:break
 time.sleep(50)
if d.count('complete')==2:
 from pull import pull
 pull('rank288a')
