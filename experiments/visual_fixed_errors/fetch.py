from pathlib import Path
import sys,json,hashlib,datetime,time
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
D=Path('ket-qua/anh-anh/P128');S=Path(__file__).parent;rd=lambda p:json.loads(p.read_bytes());sha=lambda b:hashlib.sha256(b).hexdigest()
cfg=rd(D/'lock.json');assert cfg['observer']==sha((S/'observe.py').read_bytes()) and cfg['plan']==sha((D/'plan.md').read_bytes())
header="""import os,json,hashlib
from pathlib import Path as recPath128
assert os.getpid()==50 and [p.pid for p in jobs128]==json.loads((recPath128('/kaggle/working/visual128/pids.json')).read_text())
rec128=recPath128('/kaggle/working/visual128')
"""
def get(src):
 k=submit(header+src,'rec128',35)
 with (D/'bridge.jsonl').open('a') as f:print(json.dumps([datetime.datetime.now().isoformat(),k,sha(src.encode())]),file=f)
 return json.loads(collect(k,52))
def status():
 v=get("print(json.dumps([[j.pid,j.poll(),(rec128/str(i)/'log').read_text()[-460:]] for i,j in enumerate(jobs128)]))")
 print(datetime.datetime.now(),v,flush=True)
 with (D/'progress.jsonl').open('a') as f:print(json.dumps([datetime.datetime.now().isoformat(),v]),file=f)
 return [j[1] for j in v]
if __name__=='__main__':
 for _ in range(55):
  result=status()
  if all(x is not None for x in result) or '--once' in sys.argv:break
  time.sleep(25)
 if '--once' in sys.argv:sys.exit(0)
 assert result==[0,0]
 for i in [0,1]:
  head=f"d128=rec128/'{i}'\n"
  meta,n=get(head+"print(json.dumps([json.loads((d128/'done.json').read_text()),(d128/'obs.npz').stat().st_size]))")
  dest=D/f'obs{i}.npz';buf=bytearray()
  if not dest.exists():
   for s in range(0,n,115000):
    buf.extend(bytes.fromhex(get(head+f"print(json.dumps((d128/'obs.npz').read_bytes()[{s}:{s+115000}].hex()))")))
   assert sha(buf)==meta['sha'];dest.write_bytes(buf)
  assert sha(dest.read_bytes())==meta['sha'];(D/f'done{i}.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
