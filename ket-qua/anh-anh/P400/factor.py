"""Label-aware diagnostics only. All raw states from P376 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads(Path('encoded.json').read_text());ref=json.loads((old/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','nq','qsha','beta']) and m['indices']==list(range(m['nq']))
e=np.load(old/'eval.npz');y=e['q'];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==ref['n'] and n==m['nq']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
matrix=np.fromfile('features.bin','<f4').reshape(n,4,512)
assert np.isfinite(matrix).all() and abs(np.linalg.norm(matrix,axis=2)-1).max()<1e-5
features=t.from_numpy(matrix).cuda();start=time.time();raw=[];ranks=[]
def infer(x):
 assert x.shape==(4,512)
 return (90*(x@T.T)).softmax(1)
for i,x in enumerate(features):
 mat=infer(x)
 # Evaluator only. Read targets after per-sketch representations are complete.
 ix=t.tensor(e['w'].astype('int64'),device=mat.device);valid=ix>=0
 rank=t.stack([1+(mat>mat[:,j:j+1]).sum(1) if j>=0 else t.zeros(len(mat),device=mat.device,dtype=t.long) for j in e['w']],1)
 ranks.append(rank.cpu().numpy().astype(np.uint16))
 if i%2000==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p400.npz',r=np.stack(ranks),y=y,w=e['w'],gridsha=sha256(matrix.tobytes()).hexdigest());print('done',time.time()-start,flush=True)
