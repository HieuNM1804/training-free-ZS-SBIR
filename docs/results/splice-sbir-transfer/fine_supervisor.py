from pathlib import Path
import os,sys,subprocess,json,time
p=Path('/kaggle/working/clip-rank/splice-sbir-transfer');rank=int(sys.argv[1]);split=('sketchy_1','sketchy_2')[rank]
status=p/f'paired-{split}.json'
for _ in range(600):
 try: done=status.exists() and json.loads(status.read_text()).get('complete')
 except json.JSONDecodeError: done=False
 if done:break
 time.sleep(1)
else:raise RuntimeError('Original paired study did not finish')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='42',CUBLAS_WORKSPACE_CONFIG=':4096:8')
for method in ('fine','fine-paired'):
 with (p/f'{method}-{split}.log').open('w') as log:subprocess.run([sys.executable,'-u',str(p/(method+'.py')),split],cwd=p,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
print('finished',split,flush=True)
