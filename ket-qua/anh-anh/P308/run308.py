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
indices=list(range(len(queries)))
qids=[p.relative_to(INPUT).as_posix() for p in queries]
torch.set_num_threads(1)
start=time.time()
from tf_sbir import metrics
lookup={'airplane': 10192, 'bat': 3598, 'bell': 1779, 'butterfly': 5712, 'cabin': 8657, 'camel': 13905, 'chicken': 1778, 'cow': 5690, 'cup': 708, 'deer': 5004, 'dolphin': 10200, 'door': 1026, 'giraffe': 14528, 'harp': 17635, 'helicopter': 7188, 'horse': 2297, 'mouse': 5419, 'parrot': 15026, 'pear': 11793, 'pineapple': 9110, 'raccoon': 19106, 'ray': 1393, 'rhinoceros': -1, 'rifle': 9450, 'saw': 982, 'scissors': 20055, 'seagull': 25559, 'skyscraper': -1, 'snail': 14728, 'songbird': -1, 'squirrel': 8529, 'swan': 7559, 'sword': 6791, 'tank': 3330, 'teddy_bear': -1, 'tree': 1148, 'umbrella': 10670, 'volcano': 8932, 'wheelchair': 11045, 'windmill': 22238, 'window': 2492, 'wine_bottle': -1}
labels=torch.tensor([names.index(p.parent.name) for p in photos]);ns=7
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.route308',str(N),str(len(queries)),*map(str,json.loads(Path('locked.json').read_text()))]
with sp.Popen(cmd,cwd=Path(__file__).resolve().parent,stdin=sp.PIPE,stdout=sp.PIPE) as w:
    meta=json.loads(w.stdout.readline());print('worker',meta,flush=True)
    def send(a):
        w.stdin.write(memoryview(a).cast('B'));w.stdin.flush()
    assert 'openat' in meta['denied']
    def recv(n):
        buf=w.stdout.read(n*4*32875);assert len(buf)==n*4*32875
        return np.frombuffer(buf,'<f4').reshape(n,-1)
    h=hashlib.sha256()
    with open('posterior_p.bin','wb') as out:
        for batch in data.threaded_batches(Photos(photos),8,3,False):
            a=batch.numpy();h.update(memoryview(a).cast('B'));n=len(a)
            if n<8:a=np.concatenate((a,a.copy()))
            send(a[:8]);recv(8)[:n].tofile(out)
    meta.update(gallery=h.hexdigest(),qsha=sha('\n'.join(qids).encode()),elapsed_p=time.time()-start)
    print('gallery',meta,flush=True)
    with open('posterior_q.bin','wb') as out:
        for j,p in enumerate(queries,1):
            send(pixels(p)[None]);recv(1).tofile(out)
            if j%1000==0 or j==len(queries):print(j,len(queries),time.time()-start,flush=True)
    assert w.wait()==0
qlab=[names.index(p.parent.name)for p in queries]
meta.update(elapsed=time.time()-start,names=names,n=N,nq=len(queries),psha=sha('\n'.join(p.relative_to(INPUT).as_posix()for p in photos).encode()))
np.savez('eval.npz',p=labels.numpy(),q=qlab,w=[lookup[c] for c in names])
Path('encoded.json').write_text(json.dumps(meta));print('ready for oracle',flush=True)
