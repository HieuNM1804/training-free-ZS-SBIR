import os,sys,time,subprocess,json,runpy
from pathlib import Path as P
r=P('docs/results/one-sketch');w=P.cwd();d=w.parent/'spatial-word-dependence';a=r/'sq_go07';b=d/r/'sq_go06r'
for i in range(46):
 if (b/'summary.json').exists() and not (d/r/'replay/done.txt').exists():
  os.chdir(d)
  try:
   runpy.run_path(str(r/'replay/verify.py'));runpy.run_path(str(r/'decision.py'));(r/'replay/done.txt').write_text('verified')
  finally:os.chdir(w)
 proc=subprocess.run([sys.executable,'-X','utf8',str(r/'collect.py')],capture_output=True,text=True,encoding='utf8');print(proc.stdout[-800:],flush=True)
 if proc.returncode:print(proc.stderr[-800:],flush=True);break
 if (a/'contrasts.json').exists() or (a/'failure.json').exists() or (b/'failure.json').exists():break
 time.sleep(28)
