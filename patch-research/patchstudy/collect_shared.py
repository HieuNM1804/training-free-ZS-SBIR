from send import run,R,launch
from pathlib import Path
import csv,json,hashlib,sys,time
assert hashlib.sha256((R/'shared_source_plan.md').read_bytes()).hexdigest()=='58a40050f4bdcb9ad25f1855bbc2757794be1c9330481b73fd248e7bd4eb1067'
def status(tag):
 cmd="""from pathlib import Path as _SSPath
import subprocess as _SSSub
_ssd=_SSPath('/content/fp80_b32/patchstudy')
_ssl=(_ssd/'TAG.log').read_text();print(_ssl[-5600:]);print('PROCESS',_SSSub.getoutput('ps -C python3 -o pid,stat,etime,args | grep -F TAG.py')[-180:])""".replace('TAG',tag)
 return run(cmd,'Shared-source paired analysis status')
def wait(tag,needle):
 for i in range(25):
  msg=status(tag);print(tag,msg[-340:],flush=True)
  if needle in msg:return msg
  if 'Traceback' in msg:raise RuntimeError(msg[-1400:])
  time.sleep(15)
 raise TimeoutError(msg[-400:])
log=wait('sources','DONE');(R/'sources.verify.log').write_text(log.split('PROCESS')[0].strip())
launch('shared_calc',['shared_calc.py'],['shared_calc.py']);time.sleep(4)
out=wait('shared_calc','RESULT');rows=json.loads(out.split('RESULT ')[1].splitlines()[0]);assert len(rows)==20
for line in rows:print(*[round(x,6) if isinstance(x,float) else x for x in line])
with (R/'shared_results.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split subset measure eligible matched pairs mean low high wins classes'.split());w.writerows(rows)
