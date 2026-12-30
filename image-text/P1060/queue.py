import subprocess,sys
from pathlib import Path
for net,i in [[('l14',3)],[('b16',3),('b32',3),('b32',1),('b32',2)]][int(sys.argv[1])]:
 print('start',net,i)
 with (Path(net)/f'log{i}').open('xb') as log:
  code=subprocess.call([sys.executable,'-Bu','image/run.py',str(i)],cwd=net,stdout=log,stderr=subprocess.STDOUT)
 print('exit',net,i,code)
