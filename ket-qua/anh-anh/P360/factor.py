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
# Log probabilities differ from logits by a common constant, canceled for each pair.
tokens=np.unique(rows[:,4:6].astype(int));lid={v:i for i,v in enumerate(tokens)}
sel_P=P[:,tokens].double();assert (sel_P>0).all();logP=sel_P.log()
means=t.stack([t.stack([logP[(g==c)&t.from_numpy(mask)].mean(0) for c in range(C)]) for mask in (side,~side)])
queries=np.arange(n);fold=np.zeros(n,int)
for c in range(C):fold[y==c]=np.arange(40)
counts=[];markers=[]
for ex in (0,1):
 for j in (0,1):
  edges=rows[(rows[:,2]==ex)&(rows[:,3]==j)];a,b,u,l=edges[:,[0,1,4,5]].astype(int).T
  assert len(a)==C*(C-1)//2
  W=T[u]-T[l];S=90*(q@W.T).cpu().numpy().astype(float)
  sk=S.reshape(n,-1);by=t.stack([t.tensor(sk[y==c]) for c in range(C)]).numpy()
  z=np.arange(len(a));L=by[a,:,z];R=by[b,:,z]
  check=(np.sign(L[:,:,None]-R[:,None,:]).mean((1,2))+1)/2
  print('max AUC gap',abs(check-edges[:,8]).max(),flush=True)
  assert np.max(abs(check-edges[:,8]))<.001
  loc=[lid[v] for v in u];opp=[lid[v] for v in l];pm=means[j].cpu().numpy()
  cut=(pm[a,loc]-pm[a,opp]+pm[b,loc]-pm[b,opp])/2
  loo=((L+R).sum(1)[:,None]-L-R).T/78
  for mid in (0.,cut,loo[fold]):
   win=.5+.5*np.sign(S-mid); votes=np.zeros((n,C))
   for idx,(cc,dd) in enumerate(zip(a,b)):
    votes[:,cc]+=win[:,idx];votes[:,dd]+=1-win[:,idx]
   own=votes[queries,y];assert np.allclose(votes.sum(1),C*(C-1)/2)
   counts.append(np.stack([own/(C-1),own==C-1,own==votes.max(1)],1));markers.append([ex,j])
np.savez_compressed('p360.npz',counts=counts,meta=markers,y=y,side=side);print('done',flush=True)
