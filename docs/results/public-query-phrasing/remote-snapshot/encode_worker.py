import subprocess,sys
from pathlib import Path
O=Path('/kaggle/working/clip-rank/public-query-phrasing')
for role in sys.argv[1:]:subprocess.run([sys.executable,'-u',str(O/'encode_phrasing.py'),role],check=True)
