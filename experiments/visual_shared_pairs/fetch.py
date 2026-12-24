from pathlib import Path
import sys,json,hashlib,datetime,time
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
D=Path('ket-qua/anh-anh/P129');S=Path(__file__).parent;rd=lambda p:json.loads(p.read_bytes());sha=lambda b:hashlib.sha256(b).hexdigest()
cfg=dict(plan=sha((D/'plan.md').read_bytes()));assert cfg['plan'].startswith('ae173515')
header="""import os,json,hashlib
from pathlib import Path as recPath128
assert os.getpid()==50 and [p.pid for p in jobs128]==json.loads((recPath128('/kaggle/working/visual128/pids.json')).read_text())
rec128=recPath128('/kaggle/working/visual128')
"""
def get(src):
 k=submit(header+src,'rec128',35)
 with (D/'bridge.jsonl').open('a') as f:print(json.dumps([datetime.datetime.now().isoformat(),k,sha(src.encode())]),file=f)
 return json.loads(collect(k,52))
