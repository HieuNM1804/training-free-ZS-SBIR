from pathlib import Path
import time,sys,subprocess as sp
for i in range(68):
 if all(Path(f'p1052{j}.npz').is_file() for j in range(2)): break
 a=sp.run([sys.executable,'-Bu','transfer.py','abd630','p1052','fetch'],capture_output=True,text=True)
 if 'Traceback' in a.stdout or 'Error:' in a.stdout:print(a.stdout[-1500:]);break
 if a.returncode:print(a.stderr[-700:]);
 else:print(i,[x for x in a.stdout.splitlines()if 'query' in x or 'done' in x][-3:])
 if all(Path(f'p1052{j}.npz').is_file() for j in range(2)):break
 if a.returncode and i>2:break
 time.sleep(60)
if all(Path(f'p1052{j}.npz').is_file() for j in range(2)):sp.run([sys.executable,'-Bu','report.py'],check=True)
