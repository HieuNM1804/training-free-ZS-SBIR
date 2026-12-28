from kernel import SketchKernel
from pathlib import Path
import json,sys,base64,hashlib,time
P=Path(__file__).resolve().parent
sha=lambda x:hashlib.sha256(x).hexdigest()
for f,h in json.loads((P/'replay-lock.json').read_text()).items():assert sha((P/f).read_bytes())==h
code=b'LINKS='+repr(base64.b64encode((P/'links.bin').read_bytes())).encode()+b'\n'+(P/'replay.py').read_bytes()
with SketchKernel() as k:
 if sys.argv[1]=='launch':
  print(k.run(f'''p=Path('/kaggle/working/wrong308a');X=base64.b64decode('{base64.b64encode(code).decode()}');assert hashlib.sha256(X).hexdigest()=='{sha(code)}'
for i in ('0','1'):
 d=p/i; assert (d/'encoded.json').is_file() and (d/'posterior_q.bin').is_file() and not (d/'factor559b.log').exists()
for i in ('0','1'):
 d=p/i;(d/'factor559b.py').write_bytes(X)
 with (d/'factor559b.log').open('xb') as out:
  proc=sp.Popen([sys.executable,'-Bu','factor559b.py',i],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1'),stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True); print(i,proc.pid)'''))
 else:
  for i in ('0','1'):
   root=f'/kaggle/working/wrong308a/{i}'
   state=json.loads(k.run(f'''p=Path('{root}');f=p/'p559b.npz';print(json.dumps([(p/'factor559b.log').read_text()[-460:],f.stat().st_size if f.exists() else 0,hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else '']))'''))
   log,n,h=state;print(i,log,n,h)
   if not n or 'done' not in log:continue
   dest=P/f'winner{i}.npz'
   if dest.exists():assert sha(dest.read_bytes())==h;continue
   b=bytearray()
   for j in range(0,n,45000):
    o=k.run(f"print(base64.b64encode(Path('{root}/p559b.npz').read_bytes()[{j}:{j+45000}]).decode())")
    b.extend(base64.b64decode(o,validate=True))
   assert len(b)==n and sha(b)==h;dest.write_bytes(b);print('verified',i,n)
