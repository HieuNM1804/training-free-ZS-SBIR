from send import R,run
import time,subprocess,sys
for _ in range(25):
 s=run("from pathlib import Path as _wpr\nprint(_wpr('/content/fp80_b32/patchstudy/matched.log').read_text()[-600:])",'Watch verified evaluation')
 if 'DONE' in s:
  print(s,flush=True)
  for cmd in [['summary.py','matched'],['take.py','matched']]:subprocess.run([sys.executable,'-B',*cmd],check=True)
  break
 if 'Error' in s or 'Traceback' in s:print(s);break
 time.sleep(15)

