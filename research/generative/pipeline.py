from pathlib import Path
import json,time,subprocess,sys,os
P=Path('/kaggle/working/clip-rank/generative-semantic-diagnosis')
assert Path('/kaggle/working').is_dir()
probe=P/'model-probe.json'
while not probe.exists():
    (P/'pipeline-status.json').write_text(json.dumps(dict(state='waiting_for_model_probe',pid=os.getpid())))
    time.sleep(5)
result=json.loads(probe.read_text())
assert result['returncode']==0,result
workers=[]
for gpu,splits in [(0,['sketchy_1','tuberlin']),(1,['sketchy_2'])]:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (P/('worker-'+str(gpu)+'.log')).open('w') as log:
        child=subprocess.Popen([sys.executable,'-u',str(P/'run.py'),*splits],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    workers.append(dict(gpu=gpu,splits=splits,pid=child.pid))
(P/'pilot-launch.json').write_text(json.dumps(workers,indent=2))
(P/'pipeline-status.json').write_text(json.dumps(dict(state='workers_launched',pid=os.getpid(),workers=workers)))
print('WORKERS',workers,flush=True)
