from launch import *
import gzip,numpy as np,subprocess,ast
from pathlib import Path
BPE='7b5088a527f720063f044eb928eee315f63b2fc0'
def token_ids():
    b=subprocess.check_output(['git','-C','training-free-ZS-SBIR','cat-file','blob',BPE]);assert sha(b)=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
    toks=['!']*512+[''.join(s.split())for s in gzip.decompress(b).decode().splitlines()[1:48895]]
    with tarfile.open(D.parent/'side-fp49-b1-z/runtime.tgz')as f:ids=np.load(io.BytesIO(f.extractfile('experiments/one_sketch/native_ids.npy').read())).tolist()
    with np.load(D.parent/'side-fp49-b1-z/0/paired.npz')as f:names=f['classes']
    return [ids.index(toks.index(n+'</w>')) if n+'</w>' in toks else -1 for n in names]
def getfile(path,name):
    import zlib
    f=R/name
    if f.exists():return
    a=remote(f"p=Path('{path}');print(p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())").split();n=int(a[0]);b=bytearray()
    for i in range(0,n,90000):
        raw=remote(f"print(base64.b64encode(Path('{path}').read_bytes()[{i}:{i+90000}]).decode())")
        b.extend(base64.b64decode(raw.strip(),validate=True))
    assert sha(b)==a[1];f.write_bytes(b)
RP='/kaggle/working/visual235a'
if __name__=='__main__':
    print(token_ids());print(remote(f"rp=Path('{RP}');print((rp/'log').read_text()[-950:]);print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode());print(glob.glob('/kaggle/working/visual*')[-9:]);print(open('/sys/fs/cgroup/memory.current').read())"))
    print([p.name for p in (D/'P223').glob('*')][:14]);print([p.name for p in (D/'P228').glob('*')][:14]); print((D/'P223/remote.jsonl').read_text('utf8').splitlines()[-1][-210:] if (D/'P223/remote.jsonl').exists()else '-')
