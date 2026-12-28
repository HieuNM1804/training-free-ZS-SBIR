"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
md=json.loads(Path('encoded.json').read_text());assert all(md[a]==mq[a] for a in ['nq','indices','qsha','model'])
features=t.from_numpy(np.fromfile('features.bin','<f4').reshape(n,3,512)).cuda()
err=(X[:,0]-features[:,0]).abs().amax();print('max drift',float(err),flush=True);assert err<1e-5
def H(x):return -t.special.xlogy(x,x).sum(-1)
def J(x,y):return H((x+y)*.5)-.5*(H(x)+H(y))
def infer(v):
 q,r,s=(90*(v@T.T)).double().softmax(-1)
 return t.stack([J(q,r),J(q,s),J(s,r),H(q)])
summary=t.stack([infer(x)for x in features]).cpu().numpy();assert np.isfinite(summary).all()
np.savez_compressed('p374.npz',scores=summary,drift=float(err));print('done',flush=True)
