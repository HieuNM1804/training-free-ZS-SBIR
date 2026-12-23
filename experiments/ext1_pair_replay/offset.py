"""Oracle diagnostics only. Predict effects of the V displacement with coarser image labels."""
import numpy as np, torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_pair_replay.rivals import count

def changed(X,l):
    old=X['10'].double();delta=X['11'].double()-old
    by_class=torch.stack([delta[l==c].mean(0) for c in range(25)])
    return old+delta.mean(0),old+by_class[l]

@torch.inference_mode()
def run():
    io.setup();ref=np.load(io.OUT/'readgate.npz');q,g=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(ref['cache'])==[io.sha(q),io.sha(g)]
    Q,G=[torch.load(f,map_location='cuda',weights_only=True) for f in (q,g)]
    _,gl,src=io.labels();gl=gl.cuda();y=gl[src.cuda()];rows=[]
    sk=changed(Q,y);ph=changed(G,gl)
    pairs=[(v,G['11'].double()) for v in sk]+[(Q['11'].double(),v) for v in ph]
    S=np.load(io.OUT/'rivals.npz')['x'];assert abs(S.sum(2).mean()-.315)<.05
    for i in range(0,len(y),64):
        sl=slice(i,i+64)
        rows.append(torch.stack([count(a[sl]@b.T,y[sl],gl) for a,b in pairs]).cpu())
    x=torch.cat(rows,1).numpy();assert np.isfinite(x).all()
    matrix=[];rng=np.random.default_rng(42);labels=y.cpu().numpy();src=src.numpy()
    for c in range(25):
        ids=rng.permutation(np.unique(src[labels==c])).reshape(2,50)
        matrix.append(np.stack([x[:,np.isin(src,t)].mean(1) for t in ids[::-1]]))
    np.savez(io.OUT/'offset.npz',x=np.stack(matrix),code=io.sha(__file__),dependency=io.sha(io.ROOT/'experiments/ext1_pair_replay/rivals.py'),ref=io.sha(io.OUT/'rivals.npz'))
if __name__=='__main__':run()
