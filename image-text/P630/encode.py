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
sel=[queries[i] for i in m['idx']];refs=[];labels=[];used=[]
for name in sorted(p.name for p in (INPUT/'sketch').iterdir() if p.is_dir() and p.name not in skip):
 src=defaultdict(list)
 for p in get('sketch',[name]):src[p.stem.rsplit('-',1)[0]].append(p)
 good=[s for s in sorted(src) if len(src[s])>=2]
 if len(good)<16:continue
 for s in rng.choice(good,16,replace=False):
  refs.extend(rng.choice(src[s],2,replace=False));labels.extend([len(used)]*2)
 used.append(name)
assert len(used)>70 and not(set(used)&skip) and len(refs)==32*len(used)
print('ref',len(used),len(refs),ident(refs),flush=True)
# Check the byte hashes of sketch reference against the union of both development query lists.
refhash={hashlib.sha256(f.read_bytes()).digest() for f in refs}
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(6) as ex:
 if refhash.intersection(ex.map(lambda f:hashlib.sha256(f.read_bytes()).digest(),get('sketch',sorted(skip)))):raise ValueError('duplicate across reference and dev')
np.savez_compressed('refinfo.npz',groups=labels,classes=used,refhash=ident(refs),idx=m['idx'])
bank={(p.parent.name,p.stem):p for p in get('photo',used)}
orig=[bank[(p.parent.name,p.stem.rsplit('-',1)[0])]for p in refs[::2]]
assert len(set(orig))==1328 and ident(refs)=='494d45ea7b7d7bb6efb1d6b6389b9fe91ccacfd6b75b0d4580d402fc92b7da15'
np.savez_compressed('labels.npz',p=[classes.index(f.parent.name) for f in photos],q=[classes.index(f.parent.name) for f in sel])
sp.run([sys.executable,'-Bu','-m','experiments.one_sketch.abd','prepare'],cwd=base,check=True)
start=time.time();torch.set_num_threads(1);N=len(photos)+len(orig);n=len(sel)+len(refs);width=4*512
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.abd',str(n),str(N),'90','48']
with sp.Popen(cmd,cwd=base,stdin=sp.PIPE,stdout=sp.PIPE)as w:
 meta=json.loads(w.stdout.readline());print('start',meta,flush=True)
 assert meta['sha']==m['model'];meta.update(refsha=ident(refs),R=len(refs),N=len(photos),sources=ident(orig),Q=len(sel),width=width)
 for key,files,size in [('p',photos+orig,32),('q',sel,1),('ref',refs,1)]:
  before=time.time();j=0;sha=hashlib.sha256()
  with open(key+'.bin','xb')as out:
   for x in data.threaded_batches(Photos(files),size,6,False):
    w.stdin.write(memoryview(x.numpy()).cast('B'));w.stdin.flush()
    raw=w.stdout.read(width*4*len(x));assert len(raw)==width*4*len(x);sha.update(raw);out.write(raw);j+=len(x)
    if j%1024==0 or j==len(files):print(key,j,round(time.time()-before,2),flush=True)
  assert j==len(files);meta[key]=[sha.hexdigest(),time.time()-before]
 assert w.wait()==0
Path('cache.json').write_text(json.dumps(meta));print('done',time.time()-start,flush=True)
