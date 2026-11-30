from pathlib import Path
import subprocess,sys,time
P=Path('/kaggle/working/clip-rank/generative-domain-factorial')
for split in sys.argv[1:]:
 while not all((P/(split+'-'+str(i)+'-scores.json')).exists() for i in range(2)):time.sleep(5)
 subprocess.run([sys.executable,str(P/'evaluate.py'),split],cwd=P,check=True)