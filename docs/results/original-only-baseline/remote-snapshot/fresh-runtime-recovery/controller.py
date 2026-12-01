from pathlib import Path
import subprocess,sys,os,time,json
P=Path('/kaggle/working/clip-rank');R=P/'fresh-runtime-recovery';O=P/'original-only-baseline';O.mkdir(exist_ok=True)
f=R/'tu_cache.py';s=f.read_text();old='flipped.append(normalize(model.encode_image(pixels.flip(-1)).float(),dim=1).cpu())';assert old in s;f.write_text(s.replace(old,'flipped.append(original[-1])  # compatibility slot; original-only cache'))
with open(O/'tu-stage.log','w') as log:subprocess.run([sys.executable,'-u',str(R/'tu_stage.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
start=time.time()
while not (P/'runtime-recovery/recovery-complete.json').exists():
 assert time.time()-start<1200,'Sketchy cache timeout'
 time.sleep(3)
def parallel(script,args,name):
 jobs=[]
 for gpu,a in enumerate(args):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  with open(O/(name+str(gpu)+'.log'),'w') as log:j=subprocess.Popen([sys.executable,'-u',str(script)]+a,stdout=log,stderr=subprocess.STDOUT,env=env)
  jobs.append(j)
 assert [j.wait() for j in jobs]==[0,0]
parallel(R/'tu_cache.py',[['0'],['1']],'tu-cache')
parallel(O/'run.py',[['sketchy_1','sketchy_2'],['tuberlin']],'baseline')
(O/'complete.json').write_text(json.dumps({'complete':True}))
