from kernel import *
from pathlib import Path
import sys, time
R=Path(__file__).resolve().parent
if __name__=='__main__':
 root=sys.argv[1];task=sys.argv[2];op=sys.argv[3];assert root.isalnum() and task.isalnum()
 path='/kaggle/working/'+root
 with SketchKernel() as k:
  check=k.run("print(sys.platform,Path('/kaggle/working/abd630').is_dir())")
  if check!='linux True':raise RuntimeError('Missing Kaggle offline session or abd630 folder: '+check)
  if op=='launch':
   code=(R/(task+'.py')).read_bytes();compile(code,task,'exec');h=hashlib.sha256(code).hexdigest();print(h)
   print(k.run(f"""p=Path('{path}');fn=p/'{task}.py';assert not fn.exists();b=base64.b64decode('{base64.b64encode(code).decode()}');assert hashlib.sha256(b).hexdigest()=='{h}';fn.write_bytes(b)
for i in ['0','1']:
 d=p/i
 with (d/'{task}.log').open('xb')as o:
  a=sp.Popen([sys.executable,'-Bu',str(fn),i],stdin=sp.DEVNULL,stdout=o,stderr=sp.STDOUT,cwd=d,start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'));print(i,a.pid)"""))
  else:
   for i in range(2):
    d=f'{path}/{i}';out=k.run(f"""p=Path('{d}');f=p/'{task}.npz';print(json.dumps([(p/'{task}.log').read_text()[-550:],f.stat().st_size if f.exists() else 0,hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else '']))""")
    log,n,h=json.loads(out);print(i,log,n,h)
    if not n or 'done' not in log:continue
    dest=R/f'{task}{i}.npz'
    if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==h;continue
    part=dest.with_name(f'{task}{i}_{h[:16]}.part')
    b=bytearray(part.read_bytes() if part.is_file() else b'')
    assert len(b)<=n
    for j in range(len(b),n,48000):
     a=k.run(f"print(base64.b64encode(Path('{d}/{task}.npz').read_bytes()[{j}:{j+48000}]).decode())")
     chunk=base64.b64decode(a,validate=True);assert len(chunk)==min(n-j,48000)
     with part.open('ab')as file:file.write(chunk)
     b.extend(chunk)
    assert len(b)==n and hashlib.sha256(b).hexdigest()==h;part.rename(dest);print(i,task,"done",len(b))
