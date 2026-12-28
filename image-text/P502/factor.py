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
new=root/'couple497a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a]==m[a] for a in ['qsha','model','nq','beta','indices'])
part=t.from_numpy(np.fromfile(new/'features.bin','<f4').reshape(n,7,512)).cuda();checks=float((part[:,0]-X[:,0]).abs().max());print('validation',checks,flush=True);assert checks<.00001
obs=[]
for i,x in enumerate(X):
 Z=t.cat([x,part[i,1:]],0);L=(90*(Z@T.T)).double();u=max(int(w[i]),0)
 delta=L-L[:,u,None];z=[]
 for rows in [delta[:1],delta[:23],delta[1:23:2],delta[2:23:2],t.cat([delta[:1],delta[23:]]),delta]:
  z.extend([int((rows>0).sum(1).min()),int((rows.amin(0)>0.0001).sum())])
 obs.append(z)
np.savez_compressed('p502.npz',obs=np.array(obs)+1,y=y,wi=w,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',flush=True)