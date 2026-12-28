"""Agreement test. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
U=t.nn.functional.normalize(T-T.mean(0),dim=-1);S=U[t.randperm(len(T),generator=t.Generator().manual_seed(42))];start=time.time();out=[];tok=[]
ids=t.arange(len(U),device='cuda');neighbor=[]
for sub in ids.split(512):
 M=U[sub]@U.T;M.scatter_(1,sub[:,None],-2);neighbor.append(M.argmax(1))
j=t.cat(neighbor);a=ids[(ids<j)&(j[j]==ids)];b=j[a];cs=(U[a]*U[b]).sum(1)
perm=t.randperm(len(U),generator=t.Generator().manual_seed(42)).cuda();diag=U.double().square().sum(1);F=U.double()
for x in X:
 q=(90*(x@T.T)).softmax(1);order=q.argsort(dim=1,descending=True,stable=True);value=q[0,order[0]];p=t.zeros_like(q).scatter_(1,order,value.expand_as(q)).double()
 norm=p[0].sum()**2-p[0].square().sum();full=((p@F).square().sum(1)-p.square()@diag)/norm
 def part(i,h):return 2*((p[:,i]*p[:,h])@cs.double())/norm
 out.append(t.stack([full,part(a,b),part(perm[a],perm[b])]).cpu().numpy())
np.savez_compressed('p372.npz',v=out,a=a.cpu().numpy(),b=b.cpu().numpy());print('done',len(a),time.time()-start,flush=True)
