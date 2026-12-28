from pathlib import Path
import json,tarfile,io,base64,hashlib,sys,time
from kaggle_resume import submit,collect
C=Path(__file__).resolve().parent
D=Path('ket-qua/anh-anh');R=D/'P236'
sha=lambda b:hashlib.sha256(b).hexdigest()
def remote(s):return collect(submit('import os,glob,subprocess as sp,sys,time,base64,hashlib,json\nfrom pathlib import Path\n'+s,'ablate236',timeout=80))
def start(key):
    a=D/'P228/visual.tgz';files={}
    with tarfile.open(a)as t:
        for x in t.getnames():
            if x.startswith('image/')and x.endswith('.py'):files[x[6:]]=t.extractfile(x).read()
    for f,p in [('paths.py','experiments/one_sketch/'),('probe.py','experiments/one_sketch/'),('score.py','')]:files[p+f]=(C/f).read_bytes()
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode='w:gz')as t:
        for x,data in files.items():
            compile(data,x,'exec');i=tarfile.TarInfo(x);i.size=len(data);t.addfile(i,io.BytesIO(data))
    p=b.getvalue();(R/(key+'.tgz')).write_bytes(p)
    s=f'''import tarfile,io
rp=Path('/kaggle/working/{key}');rp.mkdir()
bb=base64.b64decode('{base64.b64encode(p).decode()}');assert hashlib.sha256(bb).hexdigest()=='{sha(p)}'
with tarfile.open(fileobj=io.BytesIO(bb)) as ar: ar.extractall(rp,filter='data')
gd=sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines();print(gd);assert len(gd)==2 and min(map(int,gd))>14100
for j in [0,1]:
 d=rp/str(j);d.mkdir()
 with (d/'log').open('wb') as log:
  pr=sp.Popen([sys.executable,'-Bu','../score.py',str(j)],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(j),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
 print(pr.pid)
time.sleep(4);print([(rp/str(j)/'log').read_text()[-700:] for j in [0,1]])'''
    print(remote(s))
if __name__=='__main__':start(sys.argv[1])
