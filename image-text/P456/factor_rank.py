import numpy as np,torch as t,json,sys
from pathlib import Path
k=int(sys.argv[1]);base=Path('/kaggle/working/residual350a')/str(k)
m=json.loads(Path('encoded.json').read_text());ref=json.loads((base/'done.json').read_text());assert all(m[a]==ref[a] for a in ['nq','indices','qsha','model'])
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile('features.bin','<f4').reshape(m['nq'],23,512)).cuda();assert t.isfinite(X).all()
from hashlib import sha256
orig=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]).astype('<i4')
assert orig.shape==(len(X),23,32) and T.shape==(32875,512)
store=[];gaps=[];same=[]
for i,x in enumerate(X):
 q=x@T.T;ids=(90*q).softmax(1).topk(32,1).indices
 assert np.array_equal(np.sort(orig[i]),np.sort(ids.cpu().numpy()))
 rank=q[0].argsort(descending=True,stable=True).argsort()+1
 idx=t.tensor(orig[i],device=q.device,dtype=t.long);sel=rank[idx];store.append(sel.cpu().numpy())
 gaps.append((90*(q[0,ids[0,-1]]-q[0,idx])).cpu().numpy());same.append((sel[0]>32).sum().item())
assert not sum(same)
np.savez_compressed('p456r.npz',r=np.asarray(store,dtype='<u2'),gap=np.asarray(gaps,dtype='<f4'),qsha=m['qsha'],model=m['model'],ids=sha256(orig.tobytes()).hexdigest());print('done',len(X),flush=True)
