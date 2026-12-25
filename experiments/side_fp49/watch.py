import sys,time,subprocess,json,hashlib
from pathlib import Path
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
out=Path('ket-qua/side-fp49-b1-z')
def run(src):return collect(submit(src,'side49bz_status'))
if not (out/'launch.json').exists():
 while True:
  rc=json.loads(run('print(__import__("json").dumps([p.poll() for p in jobs166]))'));print(rc,flush=True)
  if rc==[0,0]:break
  assert all(i in (None,0) for i in rc);time.sleep(25)
 subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('build.py')),'--start'],check=True)
while True:
 s=run('''def side49check():
 import json,pathlib
 states=[]
 for i,p in enumerate(side49jobs):
  d=pathlib.Path('/kaggle/working/side49bz')/str(i)
  def tail(f):return (d/f).read_text()[-800:] if (d/f).exists() else ''
  states.append([p.poll(),tail('run.log'),tail('full/worker.stderr')])
 print(json.dumps(states))
side49check()''')
 states=json.loads(s);print([(x[0],x[1][-65:],x[2][-55:]) for x in states],flush=True)
 if any(x[0] not in (None,0) for x in states):print(states);sys.exit(1)
 if all(x[0]==0 for x in states):break
 time.sleep(40)
