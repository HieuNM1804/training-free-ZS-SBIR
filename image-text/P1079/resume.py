from pathlib import Path as P
import sys,hashlib,time,base64
sys.path[:0]=['../../../.review','.'];from kernel import SketchKernel
for i,(size,h) in enumerate([(3301478,'b6d5e9a1868d95198455f9de9fd9955ec09b3f806fcb949abc9a7846c0466b79'),(2768115,'e023d938f2a8571e31294e85a93345a0947b70ded73f73013ff476213c54350d')],1):
 dst=P(f'words{i}.npz');tmp=dst.with_suffix('.part');remote=f'/kaggle/working/ph1066a/split{i}/words1079.npz'
 if not dst.exists():
  for attempt in range(4):
   try:
    with SketchKernel() as k:
     assert k.run(f'print(hashlib.sha256(Path({remote!r}).read_bytes()).hexdigest())')==h
     with tmp.open('ab') as out:
      for j in range(out.tell(),size,48000):
       r=k.run(f'print(base64.b64encode(Path({remote!r}).read_bytes()[{j}:{j+48000}]).decode())');raw=base64.b64decode(r,validate=True);assert len(raw)==min(size-j,48000);out.write(raw);out.flush()
    assert hashlib.sha256(tmp.read_bytes()).hexdigest()==h;tmp.rename(dst);break
   except Exception as e:print(str(e)[:370],flush=True);time.sleep(4)
 assert hashlib.sha256(dst.read_bytes()).hexdigest()==h;print(i,'verified',size,flush=True)
