"""Split a pre-registered image retrieval diagnostic by query ID in the evaluator."""
from pathlib import Path
import json,hashlib,tarfile,gzip,io,sys,datetime,base64,ast
D=Path('ket-qua/anh-anh/P210')
source=Path('ket-qua/anh-anh/P115/visual.tgz')
sys.path.insert(0,'.review')
from kaggle_resume import submit,collect
sha=lambda b:hashlib.sha256(b).hexdigest()

def build():
    from path_pairs import MODES
    assert sha(source.read_bytes())=='c1cc0efb4f140d7cfd9b7fdbcd2b63684a290b8d9b1471114a31dc82d38bc274'
    with tarfile.open(source) as z:
        files={k:z.extractfile(k).read() for k in z.getnames()}
    base='image/experiments/one_sketch/'
    this=Path(__file__).resolve().parent
    lock=json.loads(files['image/lock92.json'])
    assert all(sha(files['image/'+k].replace(b'\r\n',b'\n'))==h for k,h in lock.items())
    for rel in ('paths.py','path_pairs.py','diagnostics.py'):
        files[base+rel]=(this/rel).read_bytes()
    assert (this/'plan.md').read_bytes()==(D/'plan.md').read_bytes()
    import re,diagnostics
    assert tuple(MODES)==tuple(diagnostics.MODES)
    key=base+'worker.py'
    files[key],count=re.subn(b'^MODES=.*$',b'MODES='+repr(list(MODES)).encode(),files[key],flags=re.M)
    assert count==1
    worker=files[key].decode()
    start=worker.index('    weights={')
    worker=worker[:start]+"    from .paths import banks,permutations\n    state=t.jit.load(str(ck),map_location='cpu').state_dict()\n    text,errors=banks(state)\n    print('text padding check',errors,file=sys.stderr,flush=True)\n    weights={k[7:]:v for k,v in state.items() if k.startswith('visual.')}\n    del state\n"+worker[worker.index('    model=VisionTransformer'):]
    worker=worker.replace('    del weights','    model.text=text\n    model.permutations=permutations().cuda()\n    del weights')
    worker=worker.replace('import encode,compare','import encode,compare,semantic')
    worker=worker[:worker.index('        for i in range(0,count,64):')]+"        self.qtext=self.ptext=tuple(model.text)\n        self.gallery=t.empty(5,count,((len(self.ptext[0])+127)//128)*128,device='cuda')\n        for i in range(0,count,64):\n            n=min(64,count-i)\n            raw=receive(PIXELS*n)\n            if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])\n            visual,data=self.encode(self.rgb(raw))\n            chunks.append(visual[:n].clone())\n            for j in range(0,n,8):\n                size=min(n-j,8)\n                row=semantic(tuple(x[j:j+8] for x in data),self.ptext,gallery=True)\n                self.gallery[:,i+j:i+j+size].copy_(row[:size].transpose(0,1))\n        self.features=t.cat(chunks).contiguous()\n\n"+worker[worker.index('    def rgb'):]
    worker=worker.replace('f=self.encode(self.rgb(x))[0]', 'v,q=self.encode(self.rgb(x))\n        f=(v[0],semantic(q,self.qtext)[0])')
    worker=worker.replace('return compare(self.features,f)','return compare((self.features,self.gallery),f)')
    assert 'model.text=' in worker and 'import encode,compare,semantic' in worker
    files[key]=worker.replace('visual_only','frozen_visual_text').encode()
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
    code=f"""import io,hashlib,base64,os,sys,subprocess as sp210,tarfile,json
from pathlib import Path as P210
def visual210a(b):
 root=P210('/kaggle/working/visual210a')
 assert not root.exists() and 'jobs210a' not in globals()
 assert hashlib.sha256(b).hexdigest()=={sha(blob)!r}
 assert not sp210.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 gpu=sp210.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(gpu)==2 and all('Tesla T4' in r and int(r.split(', ')[-1])<500 for r in gpu)
 assert P210('/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy').is_dir()
 assert P210('/kaggle/input/datasets/nguynminhhiuu/clipvit32').is_dir()
 jobs=[]
 for dev in [0,1]:
  d=root/str(dev)
  with tarfile.open(fileobj=io.BytesIO(b)) as z:z.extractall(d,filter='data')
  with (d/'run.log').open('xb') as sink:
   jobs.append(sp210.Popen([sys.executable,'-Bu','../run92.py'],cwd=d/'image',env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=sp210.DEVNULL,stdout=sink,stderr=sp210.STDOUT,start_new_session=True))
 print(json.dumps(dict(kernel=os.getpid(),gpu=gpu,jobs=[p.pid for p in jobs],sha=hashlib.sha256(b).hexdigest())))
 return jobs
jobs210a=visual210a(base64.b64decode({base64.b64encode(blob)!r}))"""
    compile(code,'visual210a','exec')
    key=submit(code,'visual210a_start',timeout=45)
    (D/'launch.key').write_text(key)
    result=json.loads(collect(key,wait=50))
    assert sha(blob)==result['sha']
    result.update(at=datetime.datetime.now().isoformat(),lock=lock,launcher=sha(Path(__file__).read_bytes()),plan=sha((D/'plan.md').read_bytes()))
    (D/'launch.json').write_text(json.dumps(result,indent=2))
    print(result['jobs'],result['gpu'])
