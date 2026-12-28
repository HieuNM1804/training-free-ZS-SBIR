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
labels=torch.tensor([names.index(p.parent.name) for p in photos]);ns=37
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.route277',str(N),str(len(queries)),*map(str,json.loads(Path('locked.json').read_text()))]
with sp.Popen(cmd,cwd=Path(__file__).resolve().parent,stdin=sp.PIPE,stdout=sp.PIPE) as w:
    meta=json.loads(w.stdout.readline());print('worker',meta,flush=True)
    def send(a):
        w.stdin.write(memoryview(a).cast('B'));w.stdin.flush()
    h=hashlib.sha256();fold=[]
    for batch in data.threaded_batches(Photos(photos),8,3,False):
        a=batch.numpy();fold.extend(hashlib.sha256(v.tobytes()).digest()[0]%2 for v in a);h.update(memoryview(a).cast('B'))
        if len(a)<8:a=np.concatenate((a,a.copy()))
        send(a[:8])
    meta.update(gallery=h.hexdigest(),qsha=sha('\n'.join(qids).encode()),elapsed_p=time.time()-start)
    print('gallery',meta,flush=True)

    fold=torch.tensor(fold);assert fold.numel()==N;meta["fold0"]=int((fold==0).sum());halves=[]
    res=[];words=[];labels_q=[];apcut=200 if k else N;pcut=200 if k else 100
    pos=torch.arange(1,apcut+1).float()
    for j,p in enumerate(queries,1):
        send(pixels(p)[None]);b=w.stdout.read(ns*N*4);words.append(np.frombuffer(w.stdout.read(128),dtype="<i4").reshape(32).copy())
        z=torch.from_numpy(np.frombuffer(b,dtype='<f4').copy().reshape(ns,N));assert torch.isfinite(z).all()
        lab=names.index(p.parent.name);labels_q.append(lab)
        score=((z+1.)*.5).clamp(torch.finfo(z.dtype).eps,1.)
        val,idx=score.topk(apcut,sorted=True)
        hit=(labels[idx]==lab).float()
        ap=((hit.cumsum(1)/pos)*hit).sum(1)/hit.sum(1).clamp_min(1)
        if k:precision=hit.mean(1)
        else:precision=(labels[score.topk(pcut,sorted=True).indices]==lab).float().mean(1)
        tied=(val[:,1:]==val[:,:-1]).float().mean(1)
        native=z.topk(apcut,sorted=True).indices
        ht=(labels[native]==lab).float()
        rap=((ht.cumsum(1)/pos)*ht).sum(1)/ht.sum(1).clamp_min(1)
        ids200=score.topk(200,sorted=True).indices
        changes=[]
        for r,o in enumerate([0]+[1]*36):
            ai,bi=ids200[o],ids200[r];sidx=torch.unique(torch.cat([ai,bi]))
            same=labels[sidx].eq(lab);a1=sidx[same];b1=sidx[~same]
            d0=score[o,a1,None]-score[o,b1][None,:]
            d1=score[r,a1,None]-score[r,b1][None,:]
            gain=((d0<0)&(d1>0)).sum();loss=((d0>0)&(d1<0)).sum()
            new=((labels[bi]==lab)&~torch.isin(bi,ai)).sum()
            gone=((labels[ai]==lab)&~torch.isin(ai,bi)).sum()
            changes.append(torch.stack([gain,loss,new,gone,((d0==0)|(d1==0)).sum(),torch.tensor(d0.numel())]))
        x=torch.cat([torch.stack([ap,precision,tied,rap],1).double(),torch.stack(changes).double()],1)
        if j<=3 or j%1000==0:
            ref=metrics.evaluate_batch([(row,lab)for row in z],labels,200 if k else 0,pcut)
            assert (ref-x[:,:2]).abs().max()<1e-6,(ref,x)
        def diagnostic(mask):
            ix=score[:,mask].topk(200 if k else int(mask.sum()),sorted=True).indices
            v=(labels[mask][ix]==lab).float()
            pr=(labels[mask][score[:,mask].topk(pcut,sorted=True).indices]==lab).float().mean(1)
            return torch.stack([pr,((v.cumsum(1)/pos[:v.shape[1]])*v).sum(1)/v.sum(1).clamp_min(1)])
        halves.append(torch.stack([diagnostic(fold==f) for f in (0,1)]).numpy())
        res.append(x.numpy());del z,b,score,hit,val,idx,x
        if j%250==0 or j==len(queries) or j==10:
            np.savez_compressed('part%05d.npz'%j,x=np.stack(res),y=labels_q,tokens=np.stack(words),halves=np.stack(halves));halves=[]
            res=[];words=[];labels_q=[];print(j,len(queries),time.time()-start,flush=True)
    assert w.wait()==0
meta.update(indices=list(map(int,indices)),elapsed=time.time()-start,names=names,n=N,nq=len(queries),psha=sha('\n'.join(p.relative_to(INPUT).as_posix()for p in photos).encode()))
Path('done.json').write_text(json.dumps(meta));print(meta,flush=True)


