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
rng=np.random.default_rng(42);side=np.zeros(N,dtype=bool)
for c in np.unique(y):
 ids=rng.permutation(np.where(e['p']==c)[0]);side[ids[::2]]=True
parts=[np.ones(N,bool),side,~side];refAP=np.concatenate([np.load(f)['x'] for f in sorted(base.glob('part*.npz'))])[:,1:,0]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();store=[];sel=[];gap=[];alt=[]
def ap(dot,j,i):
 vals=dot[:,parts[j]];cut=(100 if j else 200) if k else vals.shape[1]
 ids=((vals+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut,sorted=True).indices
 rel=(g[parts[j]][ids]==int(y[i])).float()
 return ((rel.cumsum(1)/t.arange(1,cut+1).float())*rel).sum(1)/rel.sum(1).clamp_min(1)
ids=t.arange(len(T),device='cuda');prior=np.load(qdir/'p353.npz');assert np.array_equal(prior['side'],side)
meta=json.loads(Path('encoded.json').read_text());assert all(meta[u]==mq[u] for u in ['model','nq','indices','qsha'])
features=t.from_numpy(np.fromfile('features.bin','<f4').reshape(n,67,512)).cuda();assert t.isfinite(features).all();hits=[];err=(features[:,::3]-X).abs().max();print('max drift',float(err),flush=True);assert err<1e-5
diag=[]
def paired(x):
 v=t.nn.functional.normalize(x[:1].double());a=t.nn.functional.normalize(t.stack([x[1::3],x[2::3]]).double(),dim=-1)
 co=(a*v).sum(-1,keepdim=True).clamp(-1,1);ang=co.acos();u=t.nn.functional.normalize(a-co*v,dim=-1)
 m=ang.amin(0);h=(v*m.cos()+u*m.sin()).float();assert (h.norm(dim=-1)-1).abs().max()<2e-6
 assert ((h[1]-h[0])@x[0]).abs().max()<2e-6
 log=90*((h-x[0])@T.T);stats=t.cat([ang[:,:,0],log.std(-1)],0)
 return h,stats
for i,x in enumerate(features):
 word=int(w[i]);valid=ids[ids!=word];row=[];hit=[];h,gap=paired(x);diag.append(gap.cpu().numpy())
 for j in [0,1]:
  z=t.cat([x[:1],h[j]])
  L=90*(z@T.T);prob=L.softmax(1);top=prob.topk(32).indices;hit.append((top==word).any(1).cpu().numpy())
  q=prob[0];vals=q[valid].sort(descending=True,stable=True).values
  order=valid[prob[:,valid].argsort(dim=1,descending=True,stable=True)];mats=q.expand_as(prob).clone();mats.scatter_(1,order,vals.expand_as(order))
  assert t.equal(mats[0],q) and (mats.sum(1)-1).abs().max()<2e-5
  if word>=0:assert (mats[:,word]==q[word]).all()
  scores=(mats@P.T).cpu();aa=np.stack([ap(scores,b,i).numpy() for b in (1,2)])
  row.append(aa)
 store.append(row);hits.append(hit)
 if i%200==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p381.npz',diag=diag,values=store,hit=hits,y=y,w=w,drift=float(err),side=side);print('done',time.time()-start,flush=True)

