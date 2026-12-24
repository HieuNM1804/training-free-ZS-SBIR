"""Split a pre-registered image-only diagnostic by query ID in the evaluator."""
from pathlib import Path
import json,hashlib,tarfile,gzip,io,sys,datetime,base64,ast
D=Path('ket-qua/anh-anh/P115')
source=Path('ket-qua/anh-anh/P114/visual.tgz')
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
sha=lambda b:hashlib.sha256(b).hexdigest()

def build():
    from path_pairs import MODES
    assert sha(source.read_bytes())=='a9d6baff021aacf372453bf48b7f8e28f092406a4805b6824058180db3cba49f'
    with tarfile.open(source) as z:
        files={k:z.extractfile(k).read() for k in z.getnames()}
    base='image/experiments/one_sketch/'
    this=Path(__file__).resolve().parent
    lock=json.loads(files['image/lock92.json'])
    assert all(sha(files['image/'+k].replace(b'\r\n',b'\n'))==h for k,h in lock.items())
    files[base+'path_pairs.py']=(this/'path_pairs.py').read_bytes()
    for k in lock:
        raw=files['image/'+k]
        ast.parse(raw)
        lock[k]=sha(raw.replace(b'\r\n',b'\n'))
    files['image/lock92.json']=json.dumps(lock,indent=2).encode()
    files['plan.md']=(D/'plan.md').read_bytes()
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w') as t:
        for k,v in sorted(files.items()):
            info=tarfile.TarInfo(k)
            info.size=len(v)
            t.addfile(info,io.BytesIO(v))
    blob=gzip.compress(stream.getvalue(),mtime=0)
    out=D/'visual.tgz'
    if out.exists():assert out.read_bytes()==blob
    else:out.write_bytes(blob)
    return blob,lock

if __name__=='__main__':
    blob,lock=build()
    print('bundle',len(blob),sha(blob),flush=True)
    if '--start' not in sys.argv:sys.exit()
    assert not (D/'launch.key').exists()
    code=f"""import io,hashlib,base64,os,sys,subprocess as sp115,tarfile,json
from pathlib import Path as P115
def visual115(b):
 root=P115('/kaggle/working/visual115')
 assert not root.exists() and 'jobs115' not in globals()
 assert hashlib.sha256(b).hexdigest()=={sha(blob)!r}
 assert not sp115.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 gpu=sp115.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(gpu)==2 and all('Tesla T4' in r and int(r.split(', ')[-1])<500 for r in gpu)
 assert P115('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy').is_dir()
 assert P115('/kaggle/input/datasets/nguynminhhiuu/clipvit32').is_dir()
 jobs=[]
 for dev in [0,1]:
  d=root/str(dev)
  with tarfile.open(fileobj=io.BytesIO(b)) as z:z.extractall(d,filter='data')
  with (d/'run.log').open('xb') as sink:
   jobs.append(sp115.Popen([sys.executable,'-Bu','../run92.py'],cwd=d/'image',env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp115.DEVNULL,stdout=sink,stderr=sp115.STDOUT,start_new_session=True))
 print(json.dumps(dict(kernel=os.getpid(),gpu=gpu,jobs=[p.pid for p in jobs],sha=hashlib.sha256(b).hexdigest())))
 return jobs
jobs115=visual115(base64.b64decode({base64.b64encode(blob)!r}))"""
    compile(code,'visual115','exec')
    key=submit(code,'visual115_start',timeout=45)
    (D/'launch.key').write_text(key)
    result=json.loads(collect(key,wait=50))
    assert sha(blob)==result['sha']
    result.update(at=datetime.datetime.now().isoformat(),lock=lock,launcher=sha(Path(__file__).read_bytes()),plan=sha((D/'plan.md').read_bytes()))
    (D/'launch.json').write_text(json.dumps(result,indent=2))
    print(result['jobs'],result['gpu'])
