import subprocess,sys
from pathlib import Path
r=Path(__file__).parent
for s in ("sketchy_1","sketchy_2"):
 code=subprocess.call([sys.executable,"-u",str(r/"norm_control.py"),s])
 if code: raise SystemExit(code)
