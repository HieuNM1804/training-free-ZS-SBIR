import subprocess,sys
from pathlib import Path
O=Path('/kaggle/working/clip-rank/text-context-consensus')
for split in sys.argv[1:]:
 subprocess.run([sys.executable,'-u',str(O/'run.py'),'--split',split],check=True)
