"""Run in isolated Kaggle evaluator. No ranking changes."""
import os,sys,json,hashlib,time,subprocess as sp
from pathlib import Path
import numpy as np
from experiments.one_sketch.evaluate import data,ext1_paths,pixels,INPUT,Photos,torch
from experiments.one_sketch.paths import IDBITS,IDSHA
import base64
names=sorted(data.UNSEEN_CLASSES['sketchy_1'])
photos,queries=ext1_paths(names,True)
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(ids.tobytes())==IDSHA
qids=[p.relative_to(INPUT).as_posix() for p in queries]
torch.set_num_threads(1)
start=time.time()
from tf_sbir import metrics
shard=int(sys.argv[1]);queries=queries[shard::2];qids=qids[shard::2]
labels=torch.tensor([names.index(p.parent.name) for p in photos]);ns=23;N=17100
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.attribution',str(len(queries))]
with sp.Popen(cmd,cwd=Path(__file__).resolve().parent,stdin=sp.PIPE,stdout=sp.PIPE) as w:
    meta=json.loads(w.stdout.readline());print('worker',meta,flush=True)
    def send(a):
        w.stdin.write(memoryview(a).cast('B'));w.stdin.flush()
    h=hashlib.sha256()
    for batch in data.threaded_batches(Photos(photos),8,3,False):
        a=batch.numpy();h.update(memoryview(a).cast('B'))
        if len(a)<8:a=np.concatenate((a,a.copy()))
        send(a)
    meta.update(gallery=h.hexdigest(),qsha=sha('\n'.join(qids).encode()),elapsed_p=time.time()-start)
    print('gallery',meta,flush=True)
    res=[]
    for j,p in enumerate(queries,1):
        send(pixels(p)[None]);b=w.stdout.read(ns*N*4)
        z=torch.from_numpy(np.frombuffer(b,dtype='<f4').copy().reshape(ns,N));assert torch.isfinite(z).all()
        lab=names.index(p.parent.name)
        a=metrics.evaluate_batch([(row,lab) for row in z],labels,0,100)
        pred=((z+1.)*.5).clamp(torch.finfo(z.dtype).eps,1.);idx=pred.topk(200,sorted=True).indices
        hits=(labels[idx]==lab).sum(1)
        res.append(torch.column_stack((a,hits)).numpy())
        if j%250==0 or j==len(queries):
            np.savez_compressed('part%05d.npz'%j,x=np.stack(res));res=[]
            print(j,len(queries),time.time()-start,flush=True)
    assert w.wait()==0
meta['elapsed']=time.time()-start
x=np.concatenate([np.load(f)['x'] for f in sorted(Path('.').glob('part*.npz'))]);assert len(x)==len(queries)
np.savez_compressed('check.npz',x=x);Path('done.json').write_text(json.dumps(meta))
print('done',meta,flush=True)
