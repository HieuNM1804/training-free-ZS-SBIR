"""P419. Frozen sketch features. No image labels or gallery data."""
import torch as t, torch.nn.functional as F, json,numpy as np, sys,hashlib
from pathlib import Path
k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
base=Path('/kaggle/working/residual350a');m=json.loads(Path('encoded.json').read_text());ref=json.loads((base/str(k)/'done.json').read_text());assert m['model']==ref['model'] and m['beta']==90
T=t.load(base/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];assert T.shape==(32875,512)
X=np.fromfile('features.bin','<f4').reshape(m['nq'],4,512);assert len(X)==[14179,12694][k] and np.isfinite(X).all()
def choose(x):
 assert x.shape==(1,512)
 # P376 uses four readouts of one sketch. Repeat only for numerical parity of the matrix product.
 h=(90*(x.expand(4,-1).contiguous()@T.T))[0].contiguous().softmax(0).topk(32).indices
 a=F.normalize(T[h[:1]],dim=1);v=T[h[1:]];z=v@a.T
 residual=lambda u:F.normalize(u-(u@a.T)*a,dim=1)
 cos=(residual(v)@residual(x).T).flatten();assert t.isfinite(cos).all()
 return h,t.stack([cos.argmax(),z.argmin(),z.argmax()])+1
h=[];ix=[]
for u in X:
 v,j=choose(t.from_numpy(u[:1]).cuda());h.append(v);ix.append(j)
np.savez_compressed('p419.npz',h=t.stack(h).cpu().numpy().astype('uint16'),pick=t.stack(ix).cpu().numpy().astype('uint8'),gridsha=hashlib.sha256(X.tobytes()).hexdigest());print('done',len(ix),flush=True)
