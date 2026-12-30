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
    top=[]
    for v in V[:,3]:
        q=(90*(v[None]@T.T)).softmax(1)
        top.append(q.topk(512).indices[0].cpu().numpy())
    tmp=out/'tmp1078.npz'
    np.savez_compressed(tmp,ids=np.asarray(top,dtype=np.uint16),idx=a['idx'],y=y,src=a['src'])
    tmp.replace(out/'words1078.npz')
