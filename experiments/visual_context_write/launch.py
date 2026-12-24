"""Split a pre-registered image-only diagnostic by query ID in the evaluator."""
from pathlib import Path
import json,hashlib,tarfile,gzip,io,sys,datetime,base64,ast
D=Path('ket-qua/anh-anh/P114')
source=Path('ket-qua/anh-anh/P113b/visual.tgz')
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
sha=lambda b:hashlib.sha256(b).hexdigest()

def build():
    from path_pairs import MODES
    assert sha(source.read_bytes())=='312dc7fc8a0667079b5c9f5e9b2355010b7b64f490e1d25ebd9e57af81837599'
    with tarfile.open(source) as z:
        files={k:z.extractfile(k).read() for k in z.getnames()}
    base='image/experiments/one_sketch/'
    this=Path(__file__).resolve().parent
    lock=json.loads(files['image/lock92.json'])
    assert all(sha(files['image/'+k].replace(b'\r\n',b'\n'))==h for k,h in lock.items())
    def sub(key,a,b):
        k=base+key+'.py'
        f=files[k].decode().replace('\r\n','\n')
        assert f.count(a)==1,(key,a)
        files[k]=f.replace(a,b).encode()
    for k in ('paths.py','path_pairs.py'):
        files[base+k]=(this/k).read_bytes().replace(b'\r\n',b'\n')
    def assign(key,name,val):
        x=files[base+key+'.py'].decode().splitlines()
        old,=[r for r in x if r.startswith(name+'=')]
        sub(key,old,name+'='+repr(val))
    assign('worker','MODES',list(MODES))
    assign('diagnostics','MODES',MODES)
    pairs=[(i,0) for i in range(1,16)]+[(i,1) for i in range(2,16)]
    pairs.extend([(6,2),(4,3),(5,3),(6,3),(7,3),(6,4),(6,5),(6,7),(6,8),(6,9),(7,5),(11,10),(11,12),(12,10),(14,13),(14,15),(15,13),(6,11),(14,6),(14,11)])
    sub('evaluate','            path_data=[]','            from .path_pairs import links\n            source_ids=None\n            path_data=[]')
    sub('evaluate','                path_data.append(path_measure(scores.numpy(),(gallery==label).numpy()))',
        '                if source_ids is None:source_ids=links(photos,audit_paths)[shard::2]\n                path_data.append(path_measure(scores.numpy(),(gallery==label).numpy(),source_ids[i]))')
    assert len(pairs)==len(set(pairs))
    assign('diagnostics','PAIRS',pairs)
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
    code=f"""import io,hashlib,base64,os,sys,subprocess as sp114,tarfile,json
from pathlib import Path as P114
def visual114(b):
 root=P114('/kaggle/working/visual114')
 assert not root.exists() and 'jobs114' not in globals()
 assert hashlib.sha256(b).hexdigest()=={sha(blob)!r}
 assert not sp114.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 gpu=sp114.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(gpu)==2 and all('Tesla T4' in r and int(r.split(', ')[-1])<500 for r in gpu)
 assert P114('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy').is_dir()
 assert P114('/kaggle/input/datasets/nguynminhhiuu/clipvit32').is_dir()
 jobs=[]
 for dev in [0,1]:
  d=root/str(dev)
  with tarfile.open(fileobj=io.BytesIO(b)) as z:z.extractall(d,filter='data')
  with (d/'run.log').open('xb') as sink:
   jobs.append(sp114.Popen([sys.executable,'-Bu','../run92.py'],cwd=d/'image',env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp114.DEVNULL,stdout=sink,stderr=sp114.STDOUT,start_new_session=True))
 print(json.dumps(dict(kernel=os.getpid(),gpu=gpu,jobs=[p.pid for p in jobs],sha=hashlib.sha256(b).hexdigest())))
 return jobs
jobs114=visual114(base64.b64decode({base64.b64encode(blob)!r}))"""
    compile(code,'visual114','exec')
    key=submit(code,'visual114_start',timeout=45)
    (D/'launch.key').write_text(key)
    result=json.loads(collect(key,wait=50))
    assert sha(blob)==result['sha']
    result.update(at=datetime.datetime.now().isoformat(),lock=lock,launcher=sha(Path(__file__).read_bytes()),plan=sha((D/'plan.md').read_bytes()))
    (D/'launch.json').write_text(json.dumps(result,indent=2))
    print(result['jobs'],result['gpu'])
