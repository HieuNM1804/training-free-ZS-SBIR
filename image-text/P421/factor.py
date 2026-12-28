"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
n=m['nq']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
newdir=Path.cwd();md=json.loads((newdir/'encoded.json').read_text());assert all(md[t]==mq[t]for t in ['nq','indices','qsha','model'])
features=t.from_numpy(np.fromfile('features.bin','<f4').reshape(n,50,512)).cuda()
assert (X[:,0]-features[:,0]).abs().max()<1e-5
perm=t.randperm(512,generator=t.Generator().manual_seed(42)).cuda();I=[];M=[]
for x,h in zip(X,features):
 top,j=(x@T.T)[0].topk(32);v=T[j[::2]]-T[j[1::2]];margin=top[::2]-top[1::2]
 patches=h[1:];avg=patches.mean(0,keepdim=True);sham=avg+(patches-avg)[:,perm]
 def vote(p):return (p@v.T).sign().sum(0)
 I.append(j);M.append(t.stack([vote(patches),margin,(avg@v.T)[0],vote(sham)]))
a=t.stack(M);assert t.isfinite(a).all()
np.savez_compressed('p421.npz',ids=t.stack(I).cpu().numpy(),s=a.cpu().numpy());print('done',a.shape,flush=True)
