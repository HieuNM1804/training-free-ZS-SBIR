from pathlib import Path
import time,json,hashlib,zipfile,subprocess,sys,os
P=Path('/kaggle/working/clip-rank/generative-semantic-diagnosis')
assert Path('/kaggle/working').is_dir()
parts=[P/('bundle-'+str(i).zfill(4)+'.part') for i in range(567)]
start=time.time()
while not all(p.exists() for p in parts):
    (P/'readiness.json').write_text(json.dumps(dict(state='waiting_for_transfer',parts=sum(p.exists() for p in parts),total=567,elapsed=time.time()-start,pid=os.getpid())))
    time.sleep(5)
archive=P/'offline-bundle.zip'
with archive.open('wb') as out:
    for part in parts:out.write(part.read_bytes())
assert archive.stat().st_size==441926800
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='3fd888689b7eb541491ee22d38eabf7751633b57344a0fc270fef454bd69a185'
with zipfile.ZipFile(archive) as z:z.extractall(P/'model')
assert hashlib.sha256((P/'model/model.safetensors').read_bytes()).hexdigest()=='03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060'
(P/'readiness.json').write_text(json.dumps(dict(state='verified',parts=567,pid=os.getpid(),elapsed=time.time()-start)))
probe="from caption import *\nimport json\nm,p,info=load()\nbefore=fingerprint(m)\nc,t=generate(m,p,[None],batch_size=1)\nafter=fingerprint(m)\nassert before==after\nprint(json.dumps(dict(caption=c,tokens=t,loading=info,parameter_hash=after)))\n"
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
result=subprocess.run([sys.executable,'-c',probe],cwd=P,env=env,capture_output=True,text=True,timeout=180)
(P/'model-probe.log').write_text(result.stdout+result.stderr)
(P/'model-probe.json').write_text(json.dumps(dict(returncode=result.returncode,seconds=time.time()-start,stdout=result.stdout,stderr=result.stderr)))
assert result.returncode==0
print('MODEL_READY',flush=True)
