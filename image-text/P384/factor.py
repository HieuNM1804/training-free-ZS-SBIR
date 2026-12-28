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
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
newdir=Path.cwd();md=json.loads((newdir/'encoded.json').read_text());assert all(md[t]==mq[t]for t in ['nq','indices','qsha','model'])
features=t.from_numpy(np.fromfile('features.bin','<f4').reshape(n,50,512)).cuda()
assert (X[:,0]-features[:,0]).abs().max()<1e-5
s=t.arange(49,device='cuda');xy=t.stack([s//7,s%7],1);far=(xy[:,None]-xy[None]).abs().amax(2)>1
perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda();control=far[perm][:,perm]
rows=[];start=time.time()
for i,x in enumerate(features):
 wi=int(w[i]);d=(X[i]@T.T)[0];order=d.argsort(descending=True,stable=True)
 if wi<0:
  rows.append([-1]+[0.]*6);continue
 j=int((order==wi).nonzero()[0,0]);lo=j//8*8;hi=min(lo+8,len(d));b=order[lo:hi];b=b[b!=wi];n1=order[max(0,j-1):j+2];n1=n1[n1!=wi];ids1=t.cat([order[j:j+1],n1,b]);idx=(x[1:]@T[ids1].T).topk(2,dim=0).indices
 rec=[j+1]
 for adj in (far,control):
  both=(~adj[idx[0],idx[1]]).double();rec.extend([float(both[0]),float(both[1:1+len(n1)].mean()),float(both[1+len(n1):].mean())])
 rows.append(rec)
np.savez_compressed('p384.npz',y=y,values=rows);print('done',time.time()-start,flush=True)
