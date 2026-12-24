from pathlib import Path
import sys,json,hashlib,time,datetime
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
p=Path(__file__).parent;D=Path('ket-qua/anh-anh/P127');B=D.parent/'P109'
read=lambda f:json.loads(f.read_bytes());sha=lambda b:hashlib.sha256(b).hexdigest()
code=(p/'observe.py').read_bytes();compile(code,'observe','exec')
cfg=dict(hash=[r['sha'] for r in read(B/'whole-vs-segments.json')['devices']],gallery=read(B/'validation.json')['gallery'],files=read(B/'launch.json')['lock'],observer=sha(code),plan=sha((D/'plan.md').read_bytes()))
print(str(cfg['gallery'])[:80]);assert isinstance(cfg['gallery'],str) and len(cfg['gallery'])==64
start=f'''def run127():
 import os,subprocess as sp,sys,json,hashlib
 from pathlib import Path
 assert os.getpid()==50 and all(x.poll()==0 for x in jobs126)
 assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 d=Path('/kaggle/working/visual127');d.mkdir();a=[]
 (d/'lock.json').write_text(json.dumps({cfg!r}));(d/'observe.py').write_bytes({code!r})
 for i in [0,1]:
  q=d/str(i);q.mkdir()
  with (q/'log').open('xb') as f:a.append(sp.Popen([sys.executable,'-Bu','../observe.py'],cwd=q,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True))
 (d/'pids.json').write_text(json.dumps([j.pid for j in a]))
 print(json.dumps([j.pid for j in a]));return a
jobs127=run127()'''
if not (D/'key').exists():
 (D/'lock.json').write_text(json.dumps(cfg,indent=2));k=submit(start,'start127',40);(D/'key').write_text(k)
print(collect((D/'key').read_text(),50))
