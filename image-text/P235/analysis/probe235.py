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
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.readout']
with sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE) as w:
    meta=json.loads(w.stdout.readline())
    print('worker',meta,flush=True)
    def exchange(raw):
        t=time.time()
        w.stdin.write(memoryview(raw).cast('B'));w.stdin.flush()
        block=w.stdout.read(len(raw)*4*6*12*4)
        x=np.frombuffer(block,dtype='<f4').reshape(len(raw),4,6,12)
        assert np.isfinite(x).all() and ((x[...,10]>0)&(x[...,10]<1.00001)).all()
        return x,time.time()-t
    out=[];h=hashlib.sha256()
    for batch in data.threaded_batches(Photos(photos),8,3,False):
        a=batch.numpy();h.update(memoryview(a).cast('B'))
        if len(a)<8:a=np.concatenate((a,a.copy()))
        out.append(exchange(a)[0])
        if len(out)%500==0:print('photos',len(out)*8,time.time()-start,flush=True)
    P=np.concatenate(out)[:len(photos)]
    meta.update(gallery=h.hexdigest(),qsha=sha('\n'.join(qids).encode()),elapsed_p=time.time()-start)
    np.savez_compressed('P.npz',v=P,y=[names.index(p.parent.name) for p in photos])
    Path('meta.json').write_text(json.dumps(meta))
    out=[];ts=[]
    for j,p in enumerate(queries,1):
        x,t=exchange(pixels(p)[None]);out.append(x);ts.append(t)
        if j%500==0 or j==len(queries):
            np.savez_compressed('q%05d.npz'%j,v=np.concatenate(out),y=[names.index(a.parent.name) for a in queries[j-len(out):j]],t=ts)
            print('sketch',j,time.time()-start,flush=True);out=[];ts=[]
    assert w.wait()==0
meta['elapsed']=time.time()-start
Path('done.json').write_text(json.dumps(meta))
print('done',meta,flush=True)
