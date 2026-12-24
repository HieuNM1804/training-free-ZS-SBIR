from pathlib import Path
import base64,hashlib,datetime,json,sys,time
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
D=Path('ket-qua/anh-anh/P117/replica');R=D.parent/'repair';K=D.parent.parent/'P119'
a=(R/'sealed.tgz').read_bytes();b=Path(__file__).with_name('replica.py').read_bytes();compile(b,'replica.py','exec')
sha=lambda s:hashlib.sha256(s).hexdigest()
when=lambda:datetime.datetime.now().isoformat()
read=lambda f:json.loads(f.read_bytes())
def remote(s):
 compile(s,'checkP117','exec');k=submit(s,'replica117',timeout=35)
 with (D/'jobs.jsonl').open('a') as f:print(json.dumps([when(),k,sha(s.encode())]),file=f)
 return json.loads(collect(k,55))
splits=['sketchy_2','tuberlin']
start=f'''def startR117(blob,audit):
 import hashlib,tarfile,json,io,subprocess as sp,sys,os
 from pathlib import Path as P
 assert os.getpid()==50 and all(j.poll()==0 for j in jobs119)
 assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 assert hashlib.sha256(blob).hexdigest()=={sha(a)!r} and hashlib.sha256(audit).hexdigest()=={sha(b)!r}
 d=P('/kaggle/working/R117');d.mkdir();jobs=[]
 for i,s in enumerate({splits!r}):
  with tarfile.open(fileobj=io.BytesIO(blob)) as t:t.extractall(d/s,filter='data')
  (d/s/'replica.py').write_bytes(audit)
  with (d/s/'log').open('xb') as f:
   jobs.append(sp.Popen([sys.executable,'-Bu','replica.py'],cwd=d/s,env=dict(os.environ,P117_SPLIT=s,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True))
 print(json.dumps([j.pid for j in jobs]))
 return jobs
import base64
r117=startR117(base64.b64decode({base64.b64encode(a)!r}),base64.b64decode({base64.b64encode(b)!r}))'''
compile(start,'start','exec')
if __name__=='__main__':
 cfg=dict(start=sha(start.encode()),audit=sha(b),bundle=sha(a),purpose='only repeatability of P117 on the original A and B, no AP selection or new predictions')
 if not (D/'plan.json').exists():(D/'plan.json').write_text(json.dumps(dict(**cfg,at=when()),indent=2))
 assert all(read(D/'plan.json')[k]==v for k,v in cfg.items())
 if not (D/'pids.json').exists():
  if '--start' not in sys.argv:print(cfg);sys.exit(0)
  assert not (D/'jobs.jsonl').exists()
  for j in range(160):
   v=json.loads((K/'remote.jsonl').read_text().strip().splitlines()[-1]);r=[x['rc'] for x in v['states']]
   if r==[0,0]:break
   assert all(x in (0,None) for x in r)
   if j%10==0:print(when(),[x['saved'][-1:] for x in v['states']],flush=True)
   time.sleep(30)
  assert r==[0,0]
  ids=remote(start);(D/'pids.json').write_text(json.dumps(ids));print(when(),ids,flush=True)
 header='from pathlib import Path as R117\nimport json\nassert [w.pid for w in r117]=='+repr(read(D/'pids.json'))+'\n'
 for j in range(80):
  a=remote(header+"print(json.dumps([[w.poll(),(R117('/kaggle/working/R117')/s/'log').read_text()[-480:]] for s,w in zip("+repr(splits)+",r117)]))")
  with (D/'progress.jsonl').open('a') as f:print(json.dumps([when(),a]),file=f)
  if all(x[0]!=None for x in a):break
  time.sleep(25)
 assert all(x[0]==0 for x in a),a
 for s in splits:
  rec=remote(header+f"print((R117('/kaggle/working/R117/{s}/replica.json')).read_text())")
  assert rec['split']==s and rec['rgb'][0]==read(R/s/'summary.json')['gallery_rgb_sha256']
  (D/(s+'.json')).write_text(json.dumps(rec,indent=2));print(s,rec['numeric_and_fixed'],rec['exact'])
