"""Split a pre-registered image-only diagnostic by query ID in the evaluator."""
from pathlib import Path
import json,hashlib,tarfile,gzip,io,sys,datetime,base64,ast
D=Path('ket-qua/anh-anh/P107')
source=Path('ket-qua/P105/image92.tgz')
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
sha=lambda b:hashlib.sha256(b).hexdigest()

def build():
    assert sha(source.read_bytes())=='faf3bd525499f8ccbf90ac8e36f5db2296b111ca035776fd6122b4ef5d0dd6e3'
    with tarfile.open(source) as z:
        files={k:z.extractfile(k).read() for k in z.getnames()}
    lock=json.loads(files['image/lock92.json'])
    assert all(sha(files['image/'+k].replace(b'\r\n',b'\n'))==h for k,h in lock.items())
    f='experiments/one_sketch/evaluate.py'
    x=files['image/'+f].decode().replace('\r\n','\n')
    def patch(old,new):
        nonlocal x
        assert x.count(old)==1,old
        x=x.replace(old,new)
    patch('    ids = [p.relative_to(INPUT).as_posix() for p in paths]', '''    shard=int(__import__('os').environ['CUDA_VISIBLE_DEVICES'])
    assert shard in [0,1] and len(paths)==14179
    audit_paths=paths
    paths=paths[shard::2]
    ids=[p.relative_to(INPUT).as_posix() for p in paths]''')
    patch('            audit(worker, paths, modes, gallery, names, out)','            audit(worker, audit_paths, modes, gallery, names, out)')
    patch('meta = dict(split="sketchy_1",','meta = dict(shard=shard,split="sketchy_1",')
    patch('    save(out/\'groups.json\',paired_ci(z))','    # Paired intervals are computed on the union of both shards.')
    patch('    print(archive, meta["paired_sha256"], flush=True)','    print(archive, meta["paired_sha256"], flush=True)')
    ast.parse(x)
    files['image/'+f]=x.encode()
    lock[f]=sha(x.encode())
    assert all('text' not in k and 'token' not in k for k in files)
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
    code=f"""import io,hashlib,base64,os,sys,subprocess as sp107,tarfile,json
from pathlib import Path as P107
def visual107(b):
 root=P107('/kaggle/working/visual107')
 assert not root.exists() and 'jobs107' not in globals()
 assert hashlib.sha256(b).hexdigest()=={sha(blob)!r}
 assert not sp107.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 gpu=sp107.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(gpu)==2 and all('Tesla T4' in r and int(r.split(', ')[-1])<500 for r in gpu)
 assert P107('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy').is_dir()
 assert P107('/kaggle/input/datasets/nguynminhhiuu/clipvit32').is_dir()
 jobs=[]
 for dev in [0,1]:
  d=root/str(dev)
  with tarfile.open(fileobj=io.BytesIO(b)) as z:z.extractall(d,filter='data')
  with (d/'run.log').open('xb') as sink:
   jobs.append(sp107.Popen([sys.executable,'-Bu','../run92.py'],cwd=d/'image',env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp107.DEVNULL,stdout=sink,stderr=sp107.STDOUT,start_new_session=True))
 print(json.dumps(dict(kernel=os.getpid(),gpu=gpu,jobs=[p.pid for p in jobs],sha=hashlib.sha256(b).hexdigest())))
 return jobs
jobs107=visual107(base64.b64decode({base64.b64encode(blob)!r}))"""
    compile(code,'visual107','exec')
    key=submit(code,'visual107_start',timeout=45)
    (D/'launch.key').write_text(key)
    result=json.loads(collect(key,wait=50))
    assert sha(blob)==result['sha']
    result.update(at=datetime.datetime.now().isoformat(),lock=lock,launcher=sha(Path(__file__).read_bytes()),plan=sha((D/'plan.md').read_bytes()))
    (D/'launch.json').write_text(json.dumps(result,indent=2))
    print(result['jobs'],result['gpu'])
