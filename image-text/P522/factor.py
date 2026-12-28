"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
X=X[:,0];L=t.cat([90*(z@T.T) for z in X.split(32)]);Q=L.softmax(1);win=L.argmax(1).cpu().numpy();i,j=np.where(win[:,None]==win);DD=t.cat([z@P.T for z in Q.split(32)]);Q1=Q.scatter(1,L.argmax(1)[:,None],0);DD1=t.cat([z@P.T for z in Q1.split(32)])
D=t.nn.functional.normalize
cos=lambda u:(D(u.double())@D(u.double()).T)[i,j].cpu().numpy()
Z=[cos(v)for v in [X,L-L.mean(1,keepdim=True),Q,Q1,DD,DD1,Q.sqrt(),DD-DD.mean(1,keepdim=True)]]
np.savez_compressed('p522.npz',sim=Z,i=i,j=j,y=y,w=w,idx=m['indices'],win=win,qsha=m['qsha'],psha=m['psha']);print('done',flush=True)