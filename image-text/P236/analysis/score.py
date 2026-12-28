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
qids=[p.relative_to(INPUT).as_posix() for p in queries]
torch.set_num_threads(1)
start=time.time()
from tf_sbir import metrics
labels=torch.tensor([names.index(p.parent.name) for p in photos]);ns=28
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.probe',str(N),str(len(queries))]
with sp.Popen(cmd,cwd=Path(__file__).resolve().parent,stdin=sp.PIPE,stdout=sp.PIPE) as w:
    meta=json.loads(w.stdout.readline());print('worker',meta,flush=True)
    def send(a):
        w.stdin.write(memoryview(a).cast('B'));w.stdin.flush()
    h=hashlib.sha256()
    for batch in data.threaded_batches(Photos(photos),8,3,False):
        a=batch.numpy();h.update(memoryview(a).cast('B'))
        if len(a)<8:a=np.concatenate((a,a.copy()))
        send(a[:8])
    meta.update(gallery=h.hexdigest(),qsha=sha('\n'.join(qids).encode()),elapsed_p=time.time()-start)
    print('gallery',meta,flush=True)
    res=[];tokens=[];top=[];labels_q=[]
    for j,p in enumerate(queries,1):
        send(pixels(p)[None]);b=w.stdout.read(ns*N*4)
        z=torch.from_numpy(np.frombuffer(b,dtype='<f4').copy().reshape(ns,N));assert torch.isfinite(z).all()
        tokens.append(np.frombuffer(w.stdout.read(440),dtype='<i4').reshape(11,10))
        lab=names.index(p.parent.name);labels_q.append(lab);batch=[(row,lab)for row in z]
        a=metrics.evaluate_batch(batch,labels,200,200)
        cut=metrics.evaluate_batch(batch,labels,0,100) if not k else a
        idx=((z+1.)*.5).clamp(torch.finfo(z.dtype).eps,1.).topk(200,sorted=True).indices
        hits=(labels[idx]==lab).sum(1);top.append(idx[:,0].numpy().astype('u2'))
        res.append(torch.column_stack((cut,a,hits)).numpy());del z,b,batch
        if j%250==0 or j==len(queries):
            np.savez_compressed('part%05d.npz'%j,x=np.stack(res),ids=np.stack(tokens).astype('u2'),top=np.stack(top),y=labels_q)
            res=[];tokens=[];top=[];labels_q=[];print(j,len(queries),time.time()-start,flush=True)
    assert w.wait()==0
meta.update(elapsed=time.time()-start,names=names,n=N,nq=len(queries),psha=sha('\n'.join(p.relative_to(INPUT).as_posix()for p in photos).encode()))
Path('done.json').write_text(json.dumps(meta));print(meta,flush=True)
