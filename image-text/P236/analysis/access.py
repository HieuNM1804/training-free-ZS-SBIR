from monitor import *
import numpy as np,gzip,ast,subprocess

def words():
 b=subprocess.check_output(['git','-C','training-free-ZS-SBIR','cat-file','blob','7b5088a527f720063f044eb928eee315f63b2fc0']);assert sha(b)=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
 toks=['!']*512+[''.join(s.split()) for s in gzip.decompress(b).decode().splitlines()[1:48895]]
 bits=ast.literal_eval(next(l.split('=',1)[1] for l in (C/'paths.py').read_text().splitlines()if l.startswith('IDBITS=')))
 ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(bits),np.uint8)));assert len(ids)==32875
 return [toks[i][:-4] if i>=512 else chr(i-256+33) for i in ids]
def get(src,dst):
 if dst.exists():return
 info=remote(f"p=Path('{src}');print(p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())").split();n=int(info[0]);b=bytearray()
 for i in range(0,n,90000):
  b.extend(base64.b64decode(remote(f"print(base64.b64encode(Path('{src}').read_bytes()[{i}:{i+90000}]).decode())").strip(),validate=True))
 assert sha(b)==info[1];dst.write_bytes(b)
if __name__=='__main__':
 print(time.ctime(),state());print(remote("print([(p.parent.parent.name,p.parent.name,p.read_text()[-660:])for p in Path('/kaggle/working').glob('cause236*/*/log')]);print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode())"));print(words()[10192]);print([p.name for p in R.iterdir()]);
 with tarfile.open(R/'cause236a.tgz')as z:
  t=z.extractfile('tf_sbir/metrics.py').read().decode();print(t[t.index('def evaluate_batch'):][:1350]);print(z.extractfile('experiments/one_sketch/paths.py').read().decode()[:1120]);
