"""Run in isolated Kaggle evaluator. No ranking changes."""
import os,sys,json,hashlib,time,subprocess as sp
from pathlib import Path
import numpy as np
from experiments.one_sketch.evaluate import data,ext1_paths,pixels,INPUT,Photos,torch
from experiments.one_sketch.paths import IDBITS,IDSHA
import base64
k=int(sys.argv[1]);names=sorted(data.UNSEEN_CLASSES['sketchy_'+str(1+k)])
photos,queries=[sorted(map(Path,data.collect_paths(INPUT,names,u)[0])) for u in ['photo','sketch']]
N=len(photos);assert (N,len(queries))==[(17100,14179),(12552,12694)][k]
assert N%8==0 or N%8==4
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(ids.tobytes())==IDSHA
rng=np.random.default_rng(42)
indices=sorted(i for c in names for i in rng.choice([j for j,p in enumerate(queries) if p.parent.name==c],40,replace=False))
queries=[queries[j] for j in indices]
qids=[p.relative_to(INPUT).as_posix() for p in queries]
torch.set_num_threads(1)
start=time.time()
from tf_sbir import metrics
labels=torch.tensor([names.index(p.parent.name) for p in photos]);ns=24
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.route468',str(N),str(len(queries)),*map(str,json.loads(Path('locked.json').read_text()))]
with sp.Popen(cmd,cwd=Path(__file__).resolve().parent,stdin=sp.PIPE,stdout=sp.PIPE) as w:
    meta=json.loads(w.stdout.readline());print('worker',meta,flush=True)
    def send(a):
        w.stdin.write(memoryview(a).cast('B'));w.stdin.flush()
    with open('features.bin','wb') as out:
        for j,p in enumerate(queries,1):
            send(pixels(p)[None]);a=w.stdout.read((5*512+3)*4);assert len(a)==(5*512+3)*4;out.write(a)
            if j%250==0:print(j,time.time()-start,flush=True)
    assert w.wait()==0
meta.update(nq=len(queries),qsha=sha('\n'.join(qids).encode()),indices=list(map(int,indices)))
Path('encoded.json').write_text(json.dumps(meta));print('encoded',time.time()-start,flush=True)

sp.run([sys.executable,'-Bu','../factor.py',str(k)],check=True)
