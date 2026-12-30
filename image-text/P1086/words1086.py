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
    T,_=banks(t.jit.load(str(ck),map_location='cpu').state_dict(),3610)
    assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
    I=np.load(out/'words1078.npz');assert np.array_equal(I['idx'],a['idx'])
    ids=t.as_tensor(I['ids'].astype('int64'),device='cuda')
    J=t.unique(ids[:,32:]);nn=t.zeros(len(T),32,dtype=t.long,device='cuda')
    for subset in J.split(512):
        sim=T[subset]@T.T
        sim.scatter_(1,subset[:,None],-2.)
        nn[subset]=sim.topk(32).indices
    data=[]
    for h in ids:
        top=t.zeros(len(T),dtype=t.bool,device='cuda');top[h]=True
        votes=top[nn[h[32:]]].sum(-1)
        data.append(votes.byte().cpu().numpy())
    tmp=out/'tmp1086.npz';np.savez_compressed(tmp,val=np.asarray(data),idx=a['idx'],ids_sha=hashlib.sha256(I['ids'].tobytes()).hexdigest());tmp.replace(out/'words1086.npz')
