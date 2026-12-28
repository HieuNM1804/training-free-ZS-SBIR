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
import struct
old=Path(['/kaggle/working/cause236b/0','/kaggle/working/cause236a/1'][k]);f=[np.load(x) for x in sorted(old.glob('part*.npz'))];x=np.concatenate([z['x']for z in f]);top=np.concatenate([z['top']for z in f]);work=np.arange(len(queries));cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.dominance',str(N),str(len(work))]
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
    assert meta['gallery']==json.loads((old/'done.json').read_text())['gallery']
    entries=[]
    for i in work:
        send(pixels(queries[i])[None]);b=w.stdout.read(N*12);dot,cos,norm=np.frombuffer(b,dtype='<f4').reshape(3,N)
        m=labels.numpy()==names.index(queries[i].parent.name);win=int(top[i,6]);opp=np.where(m!=m[win],dot,-1).argmax();ii=[win,opp];w.stdin.write(struct.pack('<ii',*ii));w.stdin.flush();e=np.frombuffer(w.stdout.read(48),dtype='<f4')
        entries.append(np.r_[i,win,opp,float(m[win]),dot.max()-dot[win],dot[ii],cos[ii],norm[ii],e]);
        if len(entries)%2000==0:print(len(entries),flush=True)
    assert w.wait()==0
np.savez_compressed('dominance.npz',a=np.stack(entries));print('done',len(entries))
