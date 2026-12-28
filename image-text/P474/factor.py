"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
#P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from torch.nn.functional import normalize
md=json.loads(Path('encoded.json').read_text());assert all(md[u]==mq[u] for u in ['model','indices','qsha','nq'])
F=t.tensor(np.fromfile('features.bin','<f4').reshape(n,254,512),device='cuda');assert (X-F[:,:23]).abs().max()<5e-5
J,I=t.tril_indices(22,22,-1,device='cuda');checks=[]
rd=t.Generator(device='cuda').manual_seed(42);B=t.tensor(e['w'],device='cuda').long().clamp_min(0);out=[];coverage=[]
for i,x in enumerate(X):
 p=F[i,23:];hot=(x@T.T)[0].topk(32).indices
 def transform(h):
  q=t.linalg.qr(h.T).Q;u=(p@q)@q.T;z=p-u
  a=t.randn((512,231),generator=rd,device=p.device);a-=q@(q.T@a);v,r=t.linalg.qr(a);v*=r.diag().sign()
  return u-z,u+t.linalg.qr(z.T,mode='r').R.T@v.T
 a,b=transform(x);_,c=transform(t.cat([x,T[hot]]))
 row=[];cov=[];errors=[]
 for j,f in enumerate([p,a,b,c]):
  err=t.stack([(p@p.T-f@f.T).abs().max(),((p-f)@x.T).abs().max(),((p-f)@T[hot].T).abs().max() if j==3 else p.new_zeros(())]);errors.append(err)
  ids=(f@T.T).topk(32,1).indices
  hist=t.zeros(len(T),device=p.device).scatter_add_(0,ids.flatten(),t.ones(ids.numel(),device=p.device))
  row.append(hist[B]);cov.append((hist>0).sum())
 checks.append(t.stack(errors));out.append(t.stack(row));coverage.append(t.stack(cov))
 if i%200==0:print(i,n,flush=True)
checks=t.stack(checks);assert checks.max()<3e-5,checks.amax((0,1))
np.savez_compressed('p474.npz',count=t.stack(out).cpu().numpy().astype('uint8'),coverage=t.stack(coverage).cpu().numpy().astype('uint16'),err=checks.amax(0).cpu().numpy(),y=y,w=e['w'],idx=m['indices']);print('done')
