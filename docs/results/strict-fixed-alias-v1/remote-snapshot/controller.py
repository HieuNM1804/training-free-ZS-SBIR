from pathlib import Path
import sys,time,subprocess,os
P=Path('/kaggle/working/clip-rank');O=P/'strict-fixed-alias-v1'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
subprocess.run([sys.executable,'-u',str(O/'strict_alias_run.py'),'tuberlin'],env=env,check=True)
while not (P/'sketchy/strict-cache-complete.json').exists():time.sleep(5)
subprocess.run([sys.executable,'-u',str(O/'strict_alias_run.py'),'sketchy_1','sketchy_2'],env=env,check=True)
