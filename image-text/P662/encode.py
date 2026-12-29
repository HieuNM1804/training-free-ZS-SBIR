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
sel=[queries[i] for i in m['idx']]
np.savez_compressed('labels.npz',p=[classes.index(f.parent.name) for f in photos],q=[classes.index(f.parent.name) for f in sel])
sp.run([sys.executable,'-Bu','-m','experiments.one_sketch.abd','prepare'],cwd=base,check=True)
start=time.time();torch.set_num_threads(1);N=len(photos);n=len(sel);width=5*512
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.abd',str(n),str(N),'90','48']
with sp.Popen(cmd,cwd=base,stdin=sp.PIPE,stdout=sp.PIPE)as w:
 meta=json.loads(w.stdout.readline());print('start',meta,flush=True)
 assert meta['sha']==m['model'];meta.update(N=len(photos),Q=len(sel),width=width)
 for key,files,size in [('p',photos,32),('q',sel,1)]:
  before=time.time();j=0;sha=hashlib.sha256()
  with open(key+'.bin','xb')as out:
   for x in data.threaded_batches(Photos(files),size,6,False):
    w.stdin.write(memoryview(x.numpy()).cast('B'));w.stdin.flush()
    raw=w.stdout.read(width*4*len(x));assert len(raw)==width*4*len(x);sha.update(raw);out.write(raw);j+=len(x)
    if j%1024==0 or j==len(files):print(key,j,round(time.time()-before,2),flush=True)
  assert j==len(files);meta[key]=[sha.hexdigest(),time.time()-before]
 assert w.wait()==0
Path('cache.json').write_text(json.dumps(meta));print('done',time.time()-start,flush=True)
