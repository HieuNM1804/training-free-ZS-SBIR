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
    B=t.nn.functional.normalize(T-T.mean(0),dim=1)
    def unit(x):return t.nn.functional.normalize(x,dim=-1)
    def witness(X):return (X*unit(X.sum(0)-X)).sum(1)
    def residual(X,u):return unit(X-(X@u)[:,None]*u)
    result=[]
    for ids in I['ids']:
        Z=B[t.as_tensor(ids.astype('int64'),device='cuda')];u=Z[0];r=Z[32:]
        result.append(t.stack([r@u,witness(r),witness(residual(r,u)),witness(residual(r,u.roll(1)))],0).cpu().numpy())
    tmp=out/'tmp1079.npz';np.savez_compressed(tmp,val=np.array(result,dtype='float16'),idx=a['idx']);tmp.replace(out/'words1079.npz')
