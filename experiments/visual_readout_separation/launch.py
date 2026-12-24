"""Split a pre-registered image-only diagnostic by query ID in the evaluator."""
from pathlib import Path
import json,hashlib,tarfile,gzip,io,sys,datetime,base64,ast
D=Path('ket-qua/anh-anh/P108')
source=Path('ket-qua/anh-anh/P107/visual.tgz')
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
sha=lambda b:hashlib.sha256(b).hexdigest()

def build():
    from path_pairs import MODES
    assert sha(source.read_bytes())=='df4dc8494928bbf9e992e05618fc99e3e91167d0996517eceb21171013bbc36a'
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
    sub('worker','t.randperm(768,','t.randperm(49,')
    assign('diagnostics','MODES',MODES)
    pairs=[(i,0) for i in range(1,16)]+[(i,1) for i in range(2,16)]+[(3,2),(4,2)]+[(6,i) for i in [2,3,4,5,7,8,9,10,11,12,13,14,15]]
    assert len(pairs)==len(set(pairs))
    assign('diagnostics','PAIRS',pairs)
    sub('diagnostics','c=measure(pred,rel)','c=measure(pred[[1,6]],rel)')
    sub('diagnostics','rp[0]-prec[0]','rp[1]-prec[1]')
    sub('diagnostics','rp[1]-prec[1]).all()\n    band','rp[6]-prec[6]).all()\n    band')
    sub('diagnostics','band=np.searchsorted([200,1000],rp[1])','band=np.searchsorted([200,1000],rp[6])')
    sub('diagnostics','denom=rp[1].astype(float)','denom=rp[6].astype(float)')
    sub('diagnostics','rp[1]-prec[1]-c','rp[6]-prec[6]-c')
    sub('diagnostics','1-mass[1].sum()','1-mass[6].sum()')
    sub('diagnostics','bad=shared & ~inside[1]','bad=shared & ~inside[6]')
    sub('diagnostics','shared & inside[1]','shared & inside[6]')
    sub('diagnostics','mass[1,bad]','mass[6,bad]')
    sub('diagnostics','rp[1,bad]','rp[6,bad]')
    sub('diagnostics','((rp[i]>1000)&inside[1]).sum()', '((rp[i]>1000)&inside[6]).sum(),rp[i].min(),(rp[i]<rp[1]).sum(),(rp[i]>rp[1]).sum()')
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
    code=f"""import io,hashlib,base64,os,sys,subprocess as sp108,tarfile,json
from pathlib import Path as P108
def visual108(b):
 root=P108('/kaggle/working/visual108')
 assert not root.exists() and 'jobs108' not in globals()
 assert hashlib.sha256(b).hexdigest()=={sha(blob)!r}
 assert not sp108.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 gpu=sp108.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(gpu)==2 and all('Tesla T4' in r and int(r.split(', ')[-1])<500 for r in gpu)
 assert P108('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy').is_dir()
 assert P108('/kaggle/input/datasets/nguynminhhiuu/clipvit32').is_dir()
 jobs=[]
 for dev in [0,1]:
  d=root/str(dev)
  with tarfile.open(fileobj=io.BytesIO(b)) as z:z.extractall(d,filter='data')
  with (d/'run.log').open('xb') as sink:
   jobs.append(sp108.Popen([sys.executable,'-Bu','../run92.py'],cwd=d/'image',env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp108.DEVNULL,stdout=sink,stderr=sp108.STDOUT,start_new_session=True))
 print(json.dumps(dict(kernel=os.getpid(),gpu=gpu,jobs=[p.pid for p in jobs],sha=hashlib.sha256(b).hexdigest())))
 return jobs
jobs108=visual108(base64.b64decode({base64.b64encode(blob)!r}))"""
    compile(code,'visual108','exec')
    key=submit(code,'visual108_start',timeout=45)
    (D/'launch.key').write_text(key)
    result=json.loads(collect(key,wait=50))
    assert sha(blob)==result['sha']
    result.update(at=datetime.datetime.now().isoformat(),lock=lock,launcher=sha(Path(__file__).read_bytes()),plan=sha((D/'plan.md').read_bytes()))
    (D/'launch.json').write_text(json.dumps(result,indent=2))
    print(result['jobs'],result['gpu'])
