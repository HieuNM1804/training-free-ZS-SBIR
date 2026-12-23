from pathlib import Path as P
import time,subprocess,sys,json
r=P('docs/results/one-sketch');a=r/'sq_go06';b=r/'sq_go06r'
for i in range(55):
 proc=subprocess.run([sys.executable,'-X','utf8',str(r/'collect.py')],capture_output=True,text=True,encoding='utf8')
 print(proc.stdout[-600:],flush=True)
 if proc.returncode:print(proc.stderr[-900:],flush=True);break
 if (b/'verified.json').exists() or any((p/'failure.json').exists() for p in (a,b)):break
 time.sleep(25)
