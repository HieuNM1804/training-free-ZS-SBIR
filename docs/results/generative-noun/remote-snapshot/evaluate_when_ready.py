from pathlib import Path
import sys,time,subprocess
P=Path('/kaggle/working/clip-rank/generative-noun-likelihood')
assert Path('/kaggle/working').is_dir()
for split in sys.argv[1:]:
    while not (P/(split+'-scores.json')).exists():time.sleep(5)
    subprocess.run([sys.executable,str(P/'evaluate.py'),split],cwd=P,check=True)
