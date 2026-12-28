"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
md=json.loads(Path('encoded.json').read_text()); assert all(m[a]==md[a] for a in ['nq','model','qsha','indices'])
from torch.nn.functional import normalize
F=t.tensor(np.fromfile('features.bin','<f4').reshape(n,254,512),device='cuda');diff=(X-F[:,:23]).abs().amax((1,2));assert diff.max()<5e-5 and F.isfinite().all()
J,I=t.tril_indices(22,22,-1,device='cuda');assert len(J)==231
both=t.zeros((22,231),device='cuda');both[I,t.arange(231)]=1;both[J,t.arange(231)]=1;assert (both.sum(1)==21).all()
B=t.tensor(e['w'],device='cuda').long().clamp_min(0);V=t.arange(len(T),device='cuda');out=[];sham=[]
for i,x in enumerate(X):
 pair=F[i,23:];add=normalize(x[1:][I]+x[1:][J]-x[:1],dim=1)
 u=x@T.T;h=(90*u).softmax(1).topk(32,1).indices
 rank=t.zeros_like(V);rank[u[0].argsort(descending=True,stable=True)]=V+1
 best=t.full_like(V,33);best.scatter_reduce_(0,h[1:].flatten(),t.arange(1,33,device='cuda').repeat(22),'amin')
 choose=(best[h[1:]]==t.arange(1,33,device='cuda'))
 a=t.zeros((3,len(T)),device='cuda');a[0].scatter_add_(0,h[1:].flatten(),choose.flatten().float())
 extra=[]
 for j,f in enumerate((pair,add)):
  ids=(f@T.T).topk(32,1).indices
  hits=t.zeros((231,len(T)),device='cuda').scatter_(1,ids,1.)
  counts=(both@hits).gather(1,h[1:]);a[j+1].scatter_add_(0,h[1:].flatten(),(choose*counts).flatten().float())
  if i<3:
   slow=t.stack([hits[(I==l)|(J==l)].sum(0)[h[l+1]] for l in range(22)])
   assert t.equal(counts,slow)
  extra.append(hits[:,B].sum(0))
 b0=t.stack((rank[B],best[B],*a[:,B],*extra),1);out.append(b0.cpu().numpy())
 j0=B[y[i]];subset=(best==best[j0])&(rank>512)&(V!=j0)&(best<=32)
 b1=a[1:]/(21*a[:1].clamp_min(1));sham.append(t.cat([subset.sum().reshape(1),b1[:,subset].sum(1)]).cpu().numpy())
 if i%100==0:print(i,n,flush=True)
np.savez_compressed('p472.npz',r=np.asarray(out,dtype='<u2'),sham=sham,y=y,w=e['w'],diff=diff.cpu().numpy(),idx=m['indices'],qsha=m['qsha']);print('done',flush=True)
