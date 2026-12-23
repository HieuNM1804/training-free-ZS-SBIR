from pathlib import Path
import sys,time,subprocess,os
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-calibration-v1'
dataset=sys.argv[1];gpu=sys.argv[2]
while not (P/'strict-seen-development'/dataset/'complete.json').exists():time.sleep(5)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
subprocess.run([sys.executable,'-u',str(O/'strict_seen_calibration.py'),dataset],env=env,check=True)
