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
# Reproduce the DD ranking. Each negative before a positive contributes 1/(rank * positive count).
test=np.zeros((n,2,C));loss=np.zeros((n,3,C+1));checked=np.zeros((n,3));labels=g.numpy()
for j in (0,1):
 edges=rows[(rows[:,2]==1)&(rows[:,3]==j)];a,b,u,l=edges[:,[0,1,4,5]].astype(int).T
 S=90*(q@(T[u]-T[l]).T).cpu().numpy()
 for z,(aa,bb) in enumerate(zip(a,b)):
  test[y==aa,j,bb]=S[y==aa,z];test[y==bb,j,aa]=-S[y==bb,z]
test[np.arange(n),:,y]=np.inf
for i,x in enumerate(X):
 prob=(90*(x@T.T)).softmax(-1); raw=(prob@P.T).cpu()
 for j,mask in enumerate(parts):
  cut=(200 if j==0 else 100) if k else mask.sum()
  ind=((raw[:,mask]+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(int(cut),sorted=True).indices[0]
  lab=labels[mask][ind.numpy()]; rel=lab==y[i];r=np.arange(1,1+len(lab));np0=rel.sum()
  if np0:
   cost=np.cumsum((rel/r)[::-1])[::-1]/np0
   loss[i,j,:C]=np.bincount(lab,weights=cost*(~rel),minlength=C)
  else:loss[i,j,-1]=1
  ap=(rel*rel.cumsum()/r).sum()/max(1,np0);chk=refAP[i,0] if j==0 else prior['quad'][i,3-j,0]
  checked[i,j]=abs(ap-chk);assert abs(1-ap-loss[i,j].sum())<1e-9
 if i%250==0:print(i,time.time()-start,checked.max(0),flush=True)
assert checked.max()<1e-5
np.savez_compressed('p361.npz',margin=test,loss=loss,y=y,gap=checked,side=side);print('done',time.time()-start,flush=True)
