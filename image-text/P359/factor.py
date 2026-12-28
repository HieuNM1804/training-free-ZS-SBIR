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
# Post-hoc only, standalone query reads cached states of one sketch.
def query(x):
 out=[x[:1]];z=x[:1]
 for i in [1,2]:
  a=x[i::2].mean(0,True);r=(a@z.T)*z;u=a-r
  norm=lambda v:v/v.norm()
  out.extend([a,r,norm(z+u),norm(z-u),u])
 return t.cat(out)
for i,x in enumerate(X):
 v=query(x);sel.append(v);pr=(90*(t.cat([v,v,x[:1]])@T.T)).softmax(1)
 assert np.array_equal(np.sort(pr[0].topk(32).indices.cpu().numpy()),np.sort(oldtokens[i,0]))
 dot=(pr@P.T).cpu()[:len(v)];cut=200 if k else N
 ids=((dot+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut,sorted=True).indices
 rel=(g[ids]==int(y[i])).float();ap=((rel.cumsum(1)/t.arange(1,cut+1).float())*rel).sum(1)/rel.sum(1).clamp_min(1)
 store.append(ap.numpy());alt.append((pr[:len(v)].topk(32).indices==int(w[i])).any(1).cpu().numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
V=t.stack(sel);C=len(e['w']);mu=t.stack([t.stack([P[(g==c)&t.from_numpy(mask)].mean(0) for c in range(C)]) for mask in (side,~side)])
rows=[]
for a in range(C):
 for b in range(a+1,C):
  for ex in (0,1):
   for j in (0,1):
    D=mu[j,a]-mu[j,b];R=mu[1-j,a]-mu[1-j,b]
    if ex:
     for c in [a,b]:
      if e['w'][c]>=0:D[int(e['w'][c])]=0
    u,l=D.argmax(),D.argmin();v=90*(V@(T[u]-T[l]));diff=v[y==a,None,:]-v[y==b][None,:,:]
    auc=.5+.5*diff.sign().mean((0,1))
    rows.append(t.cat([t.tensor([a,b,ex,j],device='cuda'),t.stack([u,l,R[u],R[l]]),auc]))
assert np.allclose(np.array(store)[:,0],refAP[:,0],atol=2e-5)
np.savez_compressed('p359.npz',rows=t.stack(rows).cpu().numpy(),ap=store,hit=alt,y=y,side=side);print('done',time.time()-start,flush=True)
