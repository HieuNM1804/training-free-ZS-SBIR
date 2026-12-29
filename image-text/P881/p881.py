from experiments.one_sketch.evaluate import INPUT, data,pixels,Photos,torch
from pathlib import Path
import numpy as np, sys, subprocess as sp, json,hashlib,time
from collections import defaultdict
k=int(sys.argv[1]);base=Path(__file__).resolve().parent
m=json.loads((base/'expected.json').read_text())[k];rng=np.random.default_rng(42)
cs=data.UNSEEN_CLASSES;classes=sorted(cs['sketchy_'+str(k+1)]);skip=set(cs['sketchy_1'])|set(cs['sketchy_2'])
get=lambda mode,cl:sorted(map(Path,data.collect_paths(INPUT,cl,mode)[0]))
photos=get('photo',classes);queries=get('sketch',classes)
def ident(paths):return hashlib.sha256('\n'.join(p.relative_to(INPUT).as_posix() for p in paths).encode()).hexdigest()
assert ident(photos)==m['psha'] and ident(queries)==m['qsha']
sel=[queries[i] for i in m['idx']];third=[];row=[];refs=[];labels=[];used=[]
for name in sorted(p.name for p in (INPUT/'sketch').iterdir() if p.is_dir() and p.name not in skip):
 src=defaultdict(list)
 for p in get('sketch',[name]):src[p.stem.rsplit('-',1)[0]].append(p)
 good=[s for s in sorted(src) if len(src[s])>=2]
 if len(good)<16:continue
 for s in rng.choice(good,16,replace=False):
  refs.extend(rng.choice(src[s],2,replace=False));labels.extend([len(used)]*2)
  rest=[v for v in src[s] if v not in refs[-2:]]
  if rest and len(used)%2==k:third.append(rest[0]);row.append(len(refs)//2-1)
 used.append(name)
assert len(used)>70 and not(set(used)&skip) and len(refs)==32*len(used)
cache=json.loads(Path('cache.json').read_text());assert len(used)==83 and ident(refs)==cache['refsha']=='494d45ea7b7d7bb6efb1d6b6389b9fe91ccacfd6b75b0d4580d402fc92b7da15'
assert len(third)==len(set(third)) and not set(third)&set(refs)
from concurrent.futures import ThreadPoolExecutor
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with ThreadPoolExecutor(6)as pool:
 hashes=set(pool.map(sha,third));assert not hashes.intersection(pool.map(sha,get('sketch',sorted(skip))))
print('checked',len(third),ident(third),flush=True);torch.set_num_threads(1);rngidx=np.array(row);start=time.time();size=8192
with sp.Popen([sys.executable,'-Bu','-m','experiments.one_sketch.abd',str(len(third)),'0','90','48'],cwd=base,stdin=sp.PIPE,stdout=sp.PIPE)as w:
 info=json.loads(w.stdout.readline());assert info['sha']==m['model'];print(info,flush=True)
 with open('third881.bin','xb')as out:
  for f in third:
   w.stdin.write(pixels(f).tobytes());w.stdin.flush();a=w.stdout.read(size);assert len(a)==size;out.write(a)
 assert w.wait(timeout=50)==0
np.savez_compressed('p881.npz',ids=rngidx,ref=ident(refs),third=ident(third),features=sha(Path('third881.bin')),model=info['sha'],code=sha(Path(__file__)),runtime=time.time()-start,info=json.dumps(info));print('done')
