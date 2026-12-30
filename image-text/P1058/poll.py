from pathlib import Path as P
import sys,time,subprocess,json
sys.path[:0]=['../../../.review','../P1052']
from kernel import SketchKernel
for attempt in range(55):
 try:
  with SketchKernel() as k:
   logs=json.loads(k.run("p=Path('/kaggle/working/fp1058a');print(json.dumps([(p/f'log{i}').read_text()[-540:] for i in [1,2]]))"))
  print(time.strftime('%H:%M:%S'),[l.splitlines()[-1] for l in logs],flush=True)
  if any('Traceback' in l or 'Error' in l for l in logs):print(logs);break
  for i,log in enumerate(logs,1):
   if 'complete' in log and not P(f'fp1058a-{i}.zip').exists():subprocess.run([sys.executable,'-B','fetch.py','fp1058a',str(i)],check=True)
  if all(P(f'fp1058a-{i}.zip').exists() for i in [1,2]):
   subprocess.run([sys.executable,'-B','report.py'],check=True);break
 except Exception as e:
  print(str(e)[:300],flush=True)
  if isinstance(e,subprocess.CalledProcessError) and 'report.py' in str(e):break
  if attempt>=3:break
 time.sleep(58)

