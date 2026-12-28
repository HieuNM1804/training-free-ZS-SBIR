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
prior=np.load('p353.npz');assert np.array_equal(prior['side'],side) and np.array_equal(prior['y'],y)
# Label-aware post-hoc probe. No retrieval scores are modified.
ref359=np.load('p359.npz');assert np.array_equal(y,ref359['y']);C=len(e['w'])
rows=ref359['rows'];q=X[:,0];assert (np.bincount(y)==40).all()
ref361=np.load('p361.npz');assert np.array_equal(y,ref361['y'])
loss=np.zeros((n,2,2,C+1));labels=g.numpy();agreement=[]
for i,x in enumerate(X):
 prob=(90*(x@T.T)).softmax(-1); raw=(prob@P.T).cpu();kd=((raw+1.)*.5).clamp(t.finfo(t.float32).eps,1.)
 sets=[]
 for mode,score in enumerate((kd,raw)):
  order=score.topk(N,sorted=True).indices[0].numpy()
  if k:
   top=score.topk(200,sorted=True).indices[0].numpy();tail=np.ones(N,bool);tail[top]=False
   order=np.concatenate([top,order[tail[order]]])
  assert len(set(order))==N and (score[0,order].diff()<=0).all()
  sets.append(order[:200]);lab=labels[order]
  for j,cut in enumerate([N,200]):
   target=lab[:cut];pos=target==y[i];r=np.arange(1,cut+1)
   if pos.any():
    cost=np.cumsum((pos/r)[::-1])[::-1]/pos.sum()
    loss[i,mode,j,:C]=np.bincount(target,weights=cost*(~pos),minlength=C)
   else:loss[i,mode,j,C]=1
   ap=(pos*pos.cumsum()/r).sum()/max(1,pos.sum());assert abs(1-ap-loss[i,mode,j].sum())<1e-9
 agreement.append(len(set(sets[0])&set(sets[1])))
 if i%250==0:print(i,time.time()-start,flush=True)
assert np.max(abs(loss[:,0,k]-ref361['loss'][:,0]))<1e-9
np.savez_compressed('p362.npz',loss=loss,y=y,overlap=agreement);print('done',time.time()-start,flush=True)
