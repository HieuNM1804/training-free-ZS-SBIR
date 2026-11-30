from pathlib import Path
import sys,subprocess
p=Path(__file__).parent
assert Path('/kaggle/working').is_dir()
for split in sys.argv[1:]:
    for script in ['extract.py','evaluate.py']:
        subprocess.run([sys.executable,'-u',str(p/script),split],cwd=p,check=True)
