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
    assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
    G=np.load(out/'fold1096.npy');assert G.shape==(n,) and np.isin(G,[0,1]).all()
    S=a['scores'];assert S.shape==(n,16,n)
    res=np.empty((2,n,c,16),dtype='float32')
    for k in range(2):
        for j in range(n):
            pos=S[j][:,(y==y[j])&(G!=k)&(np.arange(n)!=j)]
            for u in range(c):
                neg=S[j][:,(y==u)&(G!=k)&(np.arange(n)!=j)]
                res[k,j,u]=50+50*np.sign(pos[:,:,None]-neg[:,None,:]).mean((1,2))
    assert np.isfinite(res).all()
    ref=np.load(out.resolve().parent.parent/'ph1066a'/out.name/'frozen.npz')
    np.testing.assert_array_equal(ref['idx'],a['idx']);np.testing.assert_array_equal(ref['src'],a['src'])
    err=np.abs(S[:,:4]-ref['scores']).max((0,2));assert np.max(err)<2e-6
    tmp=out/'tmp1096.npz';np.savez_compressed(tmp,auc=res,err=err,idx=a['idx'],src=a['src'],fold=G);tmp.replace(out/'words1096.npz')
