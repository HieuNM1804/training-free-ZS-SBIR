from pathlib import Path
import os,sys,time,json,subprocess
p=Path('/kaggle/working/clip-rank/dclip-description-control')
while not (p.parent/'runtime-recovery/recovery-complete.json').exists():time.sleep(3)
launch=[]
for gpu,role,split in [(0,'drawing','sketchy_1'),(1,'photo','sketchy_2')]:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with open(p/(role+'-encode.log'),'w') as log:
        encode=subprocess.Popen([sys.executable,'-u',str(p/'encode.py'),role],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=p)
    with open(p/(split+'.log'),'w') as log:
        pilot=subprocess.Popen([sys.executable,'-u',str(p/'pilot.py'),split],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=p)
    launch.append(dict(gpu=gpu,role=role,split=split,encoder_pid=encode.pid,pilot_pid=pilot.pid))
(p/'launch.json').write_text(json.dumps(launch));print(json.dumps(launch))