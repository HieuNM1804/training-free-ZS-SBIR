from pathlib import Path
import sys,time,subprocess,os,json
P=Path('/kaggle/working/clip-rank');O=P/'strict-fixed-public-v1'
dataset=sys.argv[1];gpu=sys.argv[2]
while not (P/dataset/'strict-cache-complete.json').exists():time.sleep(5)
args=['sketchy_1','sketchy_2'] if dataset=='sketchy' else ['tuberlin']
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
subprocess.run([sys.executable,'-u',str(O/'strict_fixed_run.py')]+args,env=env,check=True)
