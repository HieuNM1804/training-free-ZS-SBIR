from pathlib import Path
import sys,numpy as np,json,hashlib,torch as t
out=Path('split'+sys.argv[1]);sys.path.insert(0,'image')
sys.path.insert(0,'image/audit')
exec(Path('image/run.py').read_text().split('from launch import')[0])
from experiments.one_sketch.paths import banks
with t.inference_mode():
    t.backends.cuda.matmul.allow_tf32=False
    a=np.load(out/'frozen.npz');y=a['y'];V=t.tensor(a['V'],device='cuda');n=len(y)
    assert len(set(a['src']))==n and np.all(np.bincount(y)==40)
    c=n//40
    ck,=__import__('pathlib').Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    w=t.jit.load(str(ck),map_location='cpu').state_dict()
    assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
    from experiments.one_sketch import evaluate as e
    from experiments.one_sketch import worker
    names=sorted(e.data.UNSEEN_CLASSES['sketchy_'+sys.argv[1]])
    photos=sorted(map(Path,e.data.collect_paths(e.INPUT,names,'photo')[0]))
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==worker.CHECKPOINT_SHA
    T,_=banks(w,3610)
    v=worker.VisionTransformer(224,32,768,12,12,512);v.load_state_dict({k[7:]:x for k,x in w.items() if k.startswith('visual.')});v=v.float().eval().cuda()
    t.backends.cudnn.allow_tf32=False;it=iter(e.data.threaded_batches(e.Photos(photos),64,8,False));h=hashlib.sha256()
    def receive(n):
        x=next(it);assert x.numel()==n;h.update(x.numpy().tobytes());return x
    worker.receive=receive
    ix=worker.Index(v,len(photos),T,None)
    meta=json.loads((out/'index.json').read_bytes());assert h.hexdigest()==meta['rgb']
    source=a['src'];S=a['scores'][:,3];X=ix.features[:,3];replay=[]
    for j in range(n):
        replay.append((ix.gallery@ix.words(V[j,2:3])[0])[source].cpu().numpy())
    err=np.max(np.abs(np.asarray(replay)-S));assert err<2e-6,err
    # Labels are made available for the diagnostic only after the original scores were checked.
    word=np.fromfile(out/'diagnostic1111.bin',dtype='<i4');valid=word>=0
    assert len(word)==c and (word[valid]<len(T)).all()
    B=T[t.as_tensor(word.clip(0).astype('int64'),device='cuda')]
    sketch=t.stack([V[j]@B.T for j in range(n)]).cpu().numpy()
    photo=t.cat([part@B.T for part in X.split(32)]).cpu().numpy()
    labels=np.array([names.index(p.parent.name)for p in photos],dtype='int16')
    np.testing.assert_array_equal(labels[source],y);assert np.isfinite(photo).all() and np.isfinite(sketch).all()
    tmp=out/'tmp1111.npz';np.savez_compressed(tmp,idx=a['idx'],src=source,y=y,gy=labels,sketch=sketch,photo=photo,w=word,err=err,rgb=h.hexdigest());tmp.replace(out/'words1111.npz')
