import os,sys,json,hashlib,time,subprocess as sp
from pathlib import Path
import numpy as np
from experiments.one_sketch.evaluate import data,pixels,INPUT,Photos,torch
k=int(sys.argv[1]);names=sorted(data.UNSEEN_CLASSES['sketchy_'+str(1+k)])
photos,qs=[sorted(map(Path,data.collect_paths(INPUT,names,u)[0])) for u in ['photo','sketch']]
N=len(photos);sha=lambda b:hashlib.sha256(b).hexdigest()
hashpaths=lambda items:sha('\n'.join(p.relative_to(INPUT).as_posix()for p in items).encode())
torch.set_num_threads(1);start=time.time()
with sp.Popen([sys.executable,'-Bu','-m','experiments.one_sketch.wordscan'],cwd=Path(__file__).resolve().parent,stdin=sp.PIPE,stdout=sp.PIPE) as w:
 meta=json.loads(w.stdout.readline());print(meta,flush=True);result=[];h=hashlib.sha256()
 for batch in data.threaded_batches(Photos(photos),8,3,False):
  a=batch.numpy();h.update(memoryview(a).cast('B'));n=len(a)
  if n==4:a=np.concatenate((a,a))
  w.stdin.write(memoryview(a).cast('B'));w.stdin.flush()
  result.append(np.frombuffer(w.stdout.read(8*3*10*4),dtype='<i4').reshape(8,3,10)[:n])
 w.stdin.close();assert w.wait()==0
ix={(p.parent.name,p.stem):j for j,p in enumerate(photos)};assert len(ix)==N
source=[ix[q.parent.name,q.stem.rsplit('-',1)[0]]for q in qs]
meta.update(gallery=h.hexdigest(),qsha=hashpaths(qs),psha=hashpaths(photos),elapsed=time.time()-start)
np.savez_compressed('source.npz',src=np.array(source,'u2'),py=np.array([names.index(p.parent.name)for p in photos],'u1'),tokens=np.concatenate(result).astype('u2'))
Path('source.json').write_text(json.dumps(meta));print(meta)
