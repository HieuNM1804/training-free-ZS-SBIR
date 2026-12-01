import subprocess,sys
from pathlib import Path
O=Path('/kaggle/working/clip-rank/text-concept-map')
for split in sys.argv[1:]:
 for vocab,rule in [('closed','map'),('closed','marginal'),('original','marginal')]:
  subprocess.run([sys.executable,'-u',str(O/'run.py'),'--split',split,'--vocabulary',vocab,'--rule',rule],check=True)
