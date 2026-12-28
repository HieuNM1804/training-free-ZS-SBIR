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
def agreement(q,bank):
 p=q.square().sum(1);return ((q@bank).square().sum(1)-p)/(1-p).clamp_min(1e-8)
def infer(x):
 assert x.shape==(23,512)
 L=90*(x@T.T);q=L.softmax(1);order=q.argsort(dim=1,descending=True,stable=True);a=q[0,order[0]]
 qf=t.zeros_like(q).scatter_(1,order,a.expand_as(q));assert t.equal(qf[0],q[0])
 return t.stack([agreement(qf,U),agreement(qf,S),agreement(q,U),(q*L.log_softmax(1)).sum(1)]),q.topk(32).indices
for i,x in enumerate(X):
 v,h=infer(x);out.append(v.cpu().numpy());tok.append(h.cpu().numpy())
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);assert np.array_equal(np.sort(tok,axis=-1),np.sort(oldtokens,axis=-1))
np.savez_compressed('p371.npz',selector=out);print('done',time.time()-start,flush=True)
